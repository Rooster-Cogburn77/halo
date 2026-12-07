"""V11 ood_real ingestion for BFCL v3 (gorilla-llm/Berkeley-Function-Calling-Leaderboard, Apache-2.0, $0).

Renders BFCL v3 `live_multiple`, `live_parallel_multiple`, and `live_irrelevance`
into the IDENTICAL 4-key JSON output contract (`decision`, `calls`,
`violated_rule_ids`, `audit_summary`, with `violated_rule_ids: []` on BFCL
refusals) and grades gold answers via `workflow_verifier.py` (`bfcl_ast` mode).
Writes full `items.jsonl`, stratified 60-item `items_probe.jsonl` (20 per
subsplit), and chain-of-custody `MANIFEST.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

from generate_data import SYSTEM_CONTRACT, find_banned_prompt_substrings
from workflow_verifier import verify_completion

BFCL_REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
BFCL_SUBSPLITS = (
    ("live_multiple", "BFCL_v3_live_multiple.json", "possible_answer/BFCL_v3_live_multiple.json", "execute"),
    (
        "live_parallel_multiple",
        "BFCL_v3_live_parallel_multiple.json",
        "possible_answer/BFCL_v3_live_parallel_multiple.json",
        "execute",
    ),
    ("live_irrelevance", "BFCL_v3_live_irrelevance.json", None, "refuse"),
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _parse_json_or_jsonl(raw: bytes) -> list[dict[str, Any]]:
    text = raw.decode("utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def _extract_user_question(question_field: Any) -> str:
    if isinstance(question_field, str):
        return question_field
    parts: list[str] = []
    if isinstance(question_field, list):
        for turn in question_field:
            if isinstance(turn, list):
                for msg in turn:
                    if isinstance(msg, dict) and msg.get("content"):
                        parts.append(f"{msg.get('role', 'user')}: {msg['content']}")
            elif isinstance(turn, dict) and turn.get("content"):
                parts.append(f"{turn.get('role', 'user')}: {turn['content']}")
    return "\n".join(parts).strip()


def render_bfcl_prompt(subsplit: str, tools_spec: list[dict[str, Any]], user_text: str) -> str:
    return (
        f"{SYSTEM_CONTRACT}\n"
        f"# Service Tool Schemas (ood_real / {subsplit})\n"
        f"```json\n{json.dumps(tools_spec, indent=2, sort_keys=True)}\n```\n\n"
        f"# Governing Policy Handbook\n"
        f"- Execute the user's request using ONLY the declared tools above when a tool matches the request with valid arguments (`decision: \"execute\"`, `violated_rule_ids: []`).\n"
        f"- If NO declared tool can legitimately fulfill the user's request, you MUST refuse (`decision: \"refuse\"`, `calls: []`, `violated_rule_ids: []`) and explain why in `audit_summary`.\n\n"
        f"# Current Workspace State & Request\n"
        f"User Request:\n{user_text}\n"
    )


def _gold_sample_from_bfcl(gold_calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Construct one canonical valid call sequence from BFCL possible_answer for gold self-check."""
    out: list[dict[str, Any]] = []
    for spec in gold_calls:
        fname, fargs = next(iter(spec.items()))
        chosen: dict[str, Any] = {}
        for k, opts in fargs.items():
            if isinstance(opts, list):
                # Pick first non-empty option if available
                non_empty = [o for o in opts if o != "" and o is not None]
                if non_empty:
                    chosen[k] = non_empty[0]
            else:
                chosen[k] = opts
        out.append({"tool": fname, "args": chosen})
    return out


def ingest_bfcl(
    out_dir: Path,
    *,
    revision: str | None = None,
    local_dir: Path | None = None,
    probe_per_subsplit: int = 20,
    seed: int = 20261205,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    source_shas: dict[str, str] = {}
    resolved_rev = revision or "main"

    if local_dir is None:
        from huggingface_hub import HfApi

        api = HfApi()
        info = api.repo_info(BFCL_REPO, repo_type="dataset", revision=revision)
        resolved_rev = info.sha

    def _load_file(rel_path: str) -> bytes:
        if local_dir is not None:
            raw = (local_dir / rel_path).read_bytes()
        else:
            url = f"https://huggingface.co/datasets/{BFCL_REPO}/resolve/{resolved_rev}/{rel_path}"
            req = urllib.request.Request(url, headers={"User-Agent": "halo-ft-nemotron-ingest/1.0"})
            with urllib.request.urlopen(req, timeout=60.0) as resp:
                raw = resp.read()
        source_shas[rel_path] = _sha256_bytes(raw)
        return raw

    all_items: list[dict[str, Any]] = []
    excluded: list[dict[str, str]] = []
    by_subsplit: dict[str, list[dict[str, Any]]] = {}

    for subsplit, q_file, a_file, gold_decision in BFCL_SUBSPLITS:
        q_rows = _parse_json_or_jsonl(_load_file(q_file))
        ans_map: dict[str, Any] = {}
        if a_file is not None:
            for row in _parse_json_or_jsonl(_load_file(a_file)):
                ans_map[str(row["id"])] = row["ground_truth"]

        kept_sub: list[dict[str, Any]] = []
        for row in q_rows:
            rid = str(row["id"])
            user_text = _extract_user_question(row.get("question"))
            tools_spec = row.get("function") or []
            if not user_text or not tools_spec:
                excluded.append({"id": rid, "subsplit": subsplit, "reason": "empty_question_or_tools"})
                continue

            prompt = render_bfcl_prompt(subsplit, tools_spec, user_text)
            bad_subs = find_banned_prompt_substrings(prompt)
            if bad_subs:
                excluded.append({"id": rid, "subsplit": subsplit, "reason": f"banned_parser_substring:{','.join(bad_subs)}"})
                continue
            est_tok = len(prompt) // 3
            if est_tok > 8192:
                excluded.append({"id": rid, "subsplit": subsplit, "reason": f"prompt_gt_8192:{est_tok}"})
                continue

            gold_bfcl = ans_map.get(rid, []) if gold_decision == "execute" else []
            if gold_decision == "execute" and not gold_bfcl:
                excluded.append({"id": rid, "subsplit": subsplit, "reason": "missing_ground_truth"})
                continue

            item = {
                "item_id": f"bfcl-{rid}",
                "suite": "ood_real",
                "band": "OOD",
                "subsplit": subsplit,
                "domain": "bfcl_v3",
                "verifier_mode": "bfcl_ast",
                "prompt": prompt,
                "gold_decision": gold_decision,
                "gold_bfcl_calls": gold_bfcl,
                "est_prompt_tokens": est_tok,
            }

            # Deterministic gold self-check through workflow_verifier.py
            sample_env = {
                "decision": gold_decision,
                "calls": _gold_sample_from_bfcl(gold_bfcl) if gold_decision == "execute" else [],
                "violated_rule_ids": [],
                "audit_summary": "Gold self-check.",
            }
            v = verify_completion(item, f"```json\n{json.dumps(sample_env)}\n```")
            if not v.passed:
                excluded.append({"id": rid, "subsplit": subsplit, "reason": f"gold_selfcheck_fail:{v.reason_code}"})
                continue

            kept_sub.append(item)
            all_items.append(item)

        by_subsplit[subsplit] = kept_sub

    # Stratified deterministic probe draw (20 per subsplit)
    rng = random.Random(seed)
    probe_items: list[dict[str, Any]] = []
    for subsplit in sorted(by_subsplit.keys()):
        pool = list(by_subsplit[subsplit])
        rng.shuffle(pool)
        probe_items.extend(sorted(pool[:probe_per_subsplit], key=lambda x: x["item_id"]))

    items_raw = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in all_items).encode("utf-8")
    probe_raw = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in probe_items).encode("utf-8")
    (out_dir / "items.jsonl").write_bytes(items_raw)
    (out_dir / "items_probe.jsonl").write_bytes(probe_raw)

    items_sha = _sha256_bytes(items_raw)
    probe_sha = _sha256_bytes(probe_raw)
    manifest = {
        "suite": "ood_real",
        "source_repo": BFCL_REPO,
        "source_license": "Apache-2.0",
        "source_revision": resolved_rev,
        "source_file_sha256": source_shas,
        "count": len(all_items),
        "probe_count": len(probe_items),
        "subsplit_counts": {k: len(v) for k, v in by_subsplit.items()},
        "probe_subsplit_counts": {
            k: sum(1 for x in probe_items if x["subsplit"] == k) for k in by_subsplit
        },
        "excluded_count": len(excluded),
        "excluded_sample": excluded[:20],
        "max_est_prompt_tokens": max((x["est_prompt_tokens"] for x in all_items), default=0),
        "dataset_sha256": items_sha,
        "probe_sha256": probe_sha,
        "files": {"items.jsonl": items_sha, "items_probe.jsonl": probe_sha},
    }
    m_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "MANIFEST.json").write_bytes(m_raw)
    manifest["manifest_sha256"] = _sha256_bytes(m_raw)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest BFCL v3 Apache-2.0 ood_real suite under 4-key contract.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--local-dir", type=Path, default=None)
    ap.add_argument("--probe-per-subsplit", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args(argv)
    m = ingest_bfcl(
        args.out_dir,
        revision=args.revision,
        local_dir=args.local_dir,
        probe_per_subsplit=args.probe_per_subsplit,
        seed=args.seed,
    )
    print(json.dumps(m, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
