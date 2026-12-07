"""Zero-index-drift reward blender for Stage-3 Arm B (0.7 * r_exec + 0.3 * r_wc).

`halo/entrypoints/offline_reward_scoring.py:64-70` drops unscored completions from
`row["completions"]` and overwrites `row["rewards"]`. Therefore this script NEVER
zips an external r_exec array by index: for every kept completion in `wc_scored.jsonl`,
it looks up the item by `item_id` (verifying `prompt_sha256` match) and recomputes
`r_exec = verify_completion(item, msg["content"]).reward` directly, preserving full
`reasoning_content` + `content` for on-policy Offline GRPO.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from verifier_dispatch import verify_completion


def blend_rewards(
    items_path: Path,
    wc_scored_path: Path,
    out_path: Path,
    *,
    w_exec: float = 0.7,
    w_wc: float = 0.3,
) -> dict[str, Any]:
    items = {
        it["item_id"]: it
        for it in (json.loads(ln) for ln in items_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    scored_rows = [json.loads(ln) for ln in wc_scored_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    out_rows: list[str] = []
    kept_completions = 0
    dropped_degenerate = 0
    wc_flagged_among_exec_pass = 0
    exec_pass_total = 0

    for row in scored_rows:
        iid = row["item_id"]
        if iid not in items:
            raise KeyError(f"Unknown item_id {iid!r} in {wc_scored_path}")
        item = items[iid]

        prompt_text = row["prompt"][0]["content"]
        actual_psha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        expected_psha = hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest()
        if actual_psha != expected_psha:
            raise ValueError(f"Prompt SHA mismatch on {iid}: {actual_psha} != {expected_psha}")

        comps = row["completions"]
        wc_rewards = row["rewards"]
        if len(comps) != len(wc_rewards):
            raise ValueError(f"Row {iid}: completions ({len(comps)}) != rewards ({len(wc_rewards)})")

        blended_comps: list[list[dict[str, Any]]] = []
        blended_rewards: list[float] = []
        for comp, r_wc_raw in zip(comps, wc_rewards, strict=True):
            r_wc = float(r_wc_raw)
            msg = comp[-1]
            rc = str(msg.get("reasoning_content", "")).strip()
            content = str(msg.get("content", "")).strip()
            if not rc or not content:
                continue
            r_exec = float(verify_completion(item, content).reward)
            if r_exec == 1.0:
                exec_pass_total += 1
                if r_wc < 1.0:
                    wc_flagged_among_exec_pass += 1
            r_tot = round(w_exec * r_exec + w_wc * r_wc, 6)
            blended_comps.append(comp)
            blended_rewards.append(r_tot)

        # Drop degenerate groups (<2 completions or zero spread)
        if len(blended_rewards) < 2 or max(blended_rewards) == min(blended_rewards):
            dropped_degenerate += 1
            continue

        kept_completions += len(blended_rewards)
        out_rows.append(
            json.dumps(
                {
                    "item_id": iid,
                    "prompt": row["prompt"],
                    "completions": blended_comps,
                    "rewards": blended_rewards,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(out_rows).encode("utf-8")
    out_path.write_bytes(raw)
    audit = {
        "input_rows": len(scored_rows),
        "output_rows": len(out_rows),
        "kept_completions": kept_completions,
        "dropped_degenerate_groups": dropped_degenerate,
        "exec_pass_completions": exec_pass_total,
        "wc_flagged_among_exec_pass": wc_flagged_among_exec_pass,
        "weights": {"w_exec": w_exec, "w_wc": w_wc},
        "out_sha256": hashlib.sha256(raw).hexdigest(),
    }
    audit_path = out_path.with_suffix(".audit.json")
    audit_path.write_bytes((json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Blend White Circle scores with exact workflow_verifier r_exec.")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--wc-scored", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--w-exec", type=float, default=0.7)
    ap.add_argument("--w-wc", type=float, default=0.3)
    args = ap.parse_args(argv)
    audit = blend_rewards(args.items, args.wc_scored, args.out, w_exec=args.w_exec, w_wc=args.w_wc)
    print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
