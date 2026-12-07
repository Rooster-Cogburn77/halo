"""Sharded, resumable White Circle offline-GRPO scoring runner (dry-run by default; `--go` required).

Mitigates all verified `score-offline-grpo` constraints (`whitecircle.md:106,152`, `whitecircle.py:55`):
  - Splits input JSONL into 50-row shards (checkpointed per shard -> zero full-restart re-billing).
  - Supports `--smoke-5` (5 completions, ~$0.02) pre-flight check on real 2k-6k prompts.
  - Verifies zero leaked `<think>` / `</think>` tags in `message["content"]` before any API call
    (`whitecircle.py:55` reads ONLY `message["content"]`, never `reasoning_content`).
  - Invokes `halo run score-offline-grpo <config> --input shard_k.jsonl --output scored_k.jsonl`
    with `max_concurrency: 2` in config.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

_LEAKED_THINK_RE = re.compile(r"</?think\b", re.IGNORECASE)


def _check_clean_content(rows: list[dict]) -> int:
    checked = 0
    for r_idx, row in enumerate(rows):
        for c_idx, comp in enumerate(row.get("completions", [])):
            for msg in comp:
                content = msg.get("content", "")
                if isinstance(content, str) and _LEAKED_THINK_RE.search(content):
                    raise ValueError(
                        f"Row {r_idx} completion {c_idx} has leaked <think> tag inside content; "
                        "strip/filter before White Circle scoring."
                    )
                checked += 1
    return checked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sharded resumable White Circle score-offline-grpo wrapper.")
    ap.add_argument("--config", type=Path, required=True, help="YAML with ONLY the whitecircle checklist term.")
    ap.add_argument("--input", type=Path, required=True, help="wc_input_raw.jsonl from bon_sample.py")
    ap.add_argument("--work-dir", type=Path, required=True, help="Directory for shard_*/scored_* checkpoints")
    ap.add_argument("--shard-size", type=int, default=50)
    ap.add_argument("--smoke-5", action="store_true", help="Score ONLY the first 5 completions (~$0.02 smoke)")
    ap.add_argument("--go", action="store_true", help="Actually invoke halo run score-offline-grpo (default: dry-run)")
    args = ap.parse_args(argv)

    rows = [json.loads(ln) for ln in args.input.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.smoke_5:
        smoke_rows = []
        rem = 5
        for row in rows:
            if rem <= 0:
                break
            comps = row["completions"][:rem]
            smoke_rows.append({**row, "completions": comps})
            rem -= len(comps)
        rows = smoke_rows

    n_msgs = _check_clean_content(rows)
    shards = [rows[i : i + args.shard_size] for i in range(0, len(rows), max(1, args.shard_size))]
    args.work_dir.mkdir(parents=True, exist_ok=True)

    plan = {
        "config": str(args.config),
        "input_rows": len(rows),
        "checked_messages": n_msgs,
        "shard_size": args.shard_size,
        "num_shards": len(shards),
        "smoke_5": args.smoke_5,
        "whitecircle_api_key_set": bool(os.environ.get("WHITECIRCLE_API_KEY")),
        "mode": "LIVE" if args.go else "DRY-RUN",
    }
    print(json.dumps(plan, indent=2, sort_keys=True))

    if not args.go:
        print("DRY-RUN: nothing sent to White Circle API. Re-run with --go after [OP] authorization.")
        return 0

    if not os.environ.get("WHITECIRCLE_API_KEY"):
        print("ERROR: WHITECIRCLE_API_KEY is unset; refusing live scoring.", file=sys.stderr)
        return 2

    scored_files: list[Path] = []
    for idx, shard_rows in enumerate(shards):
        in_p = args.work_dir / f"shard_{idx:04d}.jsonl"
        out_p = args.work_dir / f"scored_{idx:04d}.jsonl"
        in_p.write_bytes("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in shard_rows).encode("utf-8"))
        if out_p.exists() and out_p.stat().st_size > 0:
            print(f"[shard {idx:04d}] SKIP (already scored: {out_p})")
            scored_files.append(out_p)
            continue
        cmd = ["halo", "run", "score-offline-grpo", str(args.config), "--input", str(in_p), "--output", str(out_p)]
        print(f"[shard {idx:04d}] RUN: {' '.join(cmd)}")
        rc = subprocess.call(cmd)
        if rc != 0:
            print(f"ERROR: shard {idx:04d} failed with rc={rc}; prior shards are checkpointed.", file=sys.stderr)
            return rc
        scored_files.append(out_p)

    merged = args.work_dir / ("wc_scored_smoke5.jsonl" if args.smoke_5 else "wc_scored_merged.jsonl")
    merged_lines = []
    for sf in scored_files:
        merged_lines.extend(ln for ln in sf.read_text(encoding="utf-8").splitlines() if ln.strip())
    merged.write_bytes(("".join(ln + "\n" for ln in merged_lines)).encode("utf-8"))
    print(f"MERGED {len(merged_lines)} scored rows -> {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
