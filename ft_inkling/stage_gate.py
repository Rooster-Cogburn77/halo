"""The pre-registration's between-stage gate: read stage0's own summary, after the base decode and before any trainer.

    python ft_inkling/stage_gate.py --summary /tmp/ft_inkling/eval/base/summary.json

Exits 0 with `[PASS]` when the base's `eval_seen` greedy rate is inside [0.70, 0.90] and the capped share of that
decode is at most 0.10; otherwise exits 1 with `[FAIL]` and the numbers, and the run's script stops before the SFT.
The bands and both values are `PRE_REGISTRATION.md`'s beside this script.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="stage0's gate, read from the base decode's own summary")
    parser.add_argument("--summary", required=True, type=Path)
    args = parser.parse_args(argv)
    if not args.summary.is_file():
        print(f"[FAIL] no stage0 summary at {args.summary}: the base decode did not write one; no training")
        return 1
    try:
        split = json.loads(args.summary.read_text(encoding="utf-8"))["splits"]["eval_seen"]
        rate = split["rates"]["greedy"]["pass_rate"]
        capped = split["decode"]["by_mode"]["greedy"]["capped"]
        cases = split["decode"]["by_mode"]["greedy"]["n"]
    except (KeyError, ValueError) as exc:
        print(f"[FAIL] {args.summary} does not hold eval_seen's greedy rate and decode: {exc!r}; no training")
        return 1
    share = capped / cases if cases else 1.0
    if not 0.70 <= rate <= 0.90:
        print(f"[FAIL] base eval_seen pass {rate:.4f} is outside [0.70, 0.90]: no training")
        return 1
    if share > 0.10:
        print(f"[FAIL] stage0 truncation {capped}/{cases} = {share:.4f} is above 0.10 at the cap: no training")
        return 1
    print(f"[PASS] stage0 gate: base eval_seen {rate:.4f} in [0.70, 0.90]; truncation {capped}/{cases} = {share:.4f} <= 0.10")
    return 0


if __name__ == "__main__":
    sys.exit(main())
