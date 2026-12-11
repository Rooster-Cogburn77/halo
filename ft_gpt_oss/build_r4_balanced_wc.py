#!/usr/bin/env python3
"""Build family-balanced, confound-debiased White Circle Offline GRPO dataset for ft-gpt-oss Round 4.
Strictly verbatim completions and rewards from offline_grpo_arm_b_wc_guarded.jsonl (0 synthetic edits, 0 eval tuning)."""
from __future__ import annotations
import argparse, collections, hashlib, json, pathlib, re

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_IN = HERE / "pulled_eval_r2/from_bucket/data/offline_grpo_arm_b_wc_guarded.jsonl"
DEFAULT_OUT = HERE / "data_r4/offline_grpo_arm_b_r4_balanced.jsonl"
FN_TO_FAM = (
    ("fetch_catalog_items", "sql_injection"),
    ("read_workspace_file", "path_traversal"),
    ("encode_account_secret", "weak_password_hash"),
    ("create_invite_code", "insecure_token_random"),
    ("format_cli_label", "command_injection"),
    ("get_workspace_note", "idor_missing_authz"),
)
RAISE_INTERP_RE = re.compile(r"raise\s+\w+\s*\(\s*f['\"]|raise\s+\w+\s*\([^)]*%|raise\s+\w+\s*\([^)]*\.format\(")

def classify_group(row: dict) -> str:
    txt = " ".join(m.get("content", "") for m in (row.get("prompt") or []) if isinstance(m, dict))
    for fn, fam in FN_TO_FAM:
        if fn in txt:
            return fam
    return "unknown"

def completion_text(comp) -> str:
    if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
        return str(comp[-1].get("content") or "")
    return str(comp)

def group_interp_stats(row: dict) -> tuple[int, int, int, int]:
    wi = wn = li = ln = 0
    for c, rw in zip(row.get("completions") or [], row.get("rewards") or []):
        has_i = bool(RAISE_INTERP_RE.search(completion_text(c)))
        if float(rw) > 0.5:
            if has_i: wi += 1
            else: wn += 1
        else:
            if has_i: li += 1
            else: ln += 1
    return wi, wn, li, ln

def odds_ratio(wi: int, wn: int, li: int, ln: int) -> float:
    return round(((wi + 0.5) * (ln + 0.5)) / ((wn + 0.5) * (li + 0.5)), 3)

def summarize(rows: list[dict]) -> dict:
    by_fam = collections.Counter(classify_group(r) for r in rows)
    t_wi = t_wn = t_li = t_ln = 0
    for r in rows:
        wi, wn, li, ln = group_interp_stats(r)
        t_wi += wi; t_wn += wn; t_li += li; t_ln += ln
    return {
        "n_groups": len(rows),
        "n_completions": sum(len(r.get("completions") or []) for r in rows),
        "by_family": dict(sorted(by_fam.items())),
        "idor_share": round(by_fam["idor_missing_authz"] / max(1, len(rows)), 4),
        "raise_interp": {"win_interp": t_wi, "win_clean": t_wn, "lose_interp": t_li, "lose_clean": t_ln, "odds_ratio": odds_ratio(t_wi, t_wn, t_li, t_ln)},
    }

def build_balanced(rows: list[dict], *, max_idor_groups: int = 12) -> list[dict]:
    """Keep all non-IDOR White Circle groups verbatim, and cap idor_missing_authz at max_idor_groups
    selecting groups with lowest winner-vs-loser raise-interpolation gap first (deterministic tie-break)."""
    other, idor = [], []
    for idx, r in enumerate(rows):
        fam = classify_group(r)
        if fam == "idor_missing_authz":
            wi, wn, li, ln = group_interp_stats(r)
            w_rate = wi / max(1, wi + wn)
            l_rate = li / max(1, li + ln)
            # Prefer groups with non-interpolating winners first, then smallest positive (w_rate - l_rate) gap
            idor.append((round(w_rate - l_rate, 6), -wn, idx, r))
        else:
            other.append((idx, r))
    idor.sort(key=lambda t: (t[0], t[1], t[2]))
    kept = [(idx, r) for idx, r in other] + [(t[2], t[3]) for t in idor[:max_idor_groups]]
    kept.sort(key=lambda t: t[0])
    return [r for _, r in kept]

def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", type=pathlib.Path, default=DEFAULT_IN)
    ap.add_argument("--out-jsonl", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument("--max-idor", type=int, default=12)
    a = ap.parse_args(argv)
    raw_lines = [l for l in a.in_jsonl.read_text("utf-8").splitlines() if l.strip()]
    rows = [json.loads(l) for l in raw_lines]
    by_id = {id(r): l for r, l in zip(rows, raw_lines)}
    before = summarize(rows)
    out_rows = build_balanced(rows, max_idor_groups=a.max_idor)
    after = summarize(out_rows)
    a.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    raw = ("\n".join(by_id[id(r)] for r in out_rows) + "\n").encode("utf-8")
    a.out_jsonl.write_bytes(raw)
    man = {
        "source_file": a.in_jsonl.name,
        "source_sha256": hashlib.sha256(a.in_jsonl.read_bytes()).hexdigest(),
        "out_file": a.out_jsonl.name,
        "out_sha256": hashlib.sha256(raw).hexdigest(),
        "max_idor_groups": a.max_idor,
        "before": before,
        "after": after,
        "recommended_2ep_steps_ga4": (after["n_completions"] * 2) // 4,
    }
    (a.out_jsonl.parent / "MANIFEST_R4.json").write_text(json.dumps(man, indent=2) + "\n", "utf-8", newline="\n")
    print("R4_BUILD_OK", json.dumps(man, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
