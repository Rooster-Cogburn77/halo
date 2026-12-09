"""ft-meta lane: SFT exporter — items.jsonl -> sft_train.jsonl (messages schema).

[OP] audit B2: `generate_data.py` emits no `messages` column, so pointing
`conversation_field: messages` at items.jsonl would fail the SFT loader's
reject_missing_render_column. This exporter converts frozen items into the
schema Halo's SFT loader consumes; local `.jsonl` loading is statically VERIFIED
(audit C2: `halo/data/sources/loading.py:88-95` via `load_dataset("json",
data_files=...)`).

Row shape (design §5.3):

    {"messages": [
        {"role": "user", "content": <contract-rendered prompt>},
        {"role": "assistant", "content": "```sql\\n<gold SQL>\\n```",
         "reasoning_content": <plan trace, when present>}
    ]}

- The assistant `content` trains the extraction contract: exactly one ```sql
  fence (the verifier's locked extraction rule, §4.2).
- `reasoning_content` carries the plan trace ONLY when the item has one
  (`item["plan"]`, populated by the Phase-3 trace step: generator plan traces /
  Nebius rationales, design §5.2). Inline thinking in `content` is forbidden
  (§0.2.2) — the template emits `to=self` only from `reasoning_content`.
- Rows are emitted messages-only (no extra columns) so the loader sees exactly
  the conversation contract; provenance stays in items.jsonl + MANIFEST.json.
- Deterministic: input order preserved, LF output, no timestamps.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", type=Path, required=True, help="frozen items.jsonl (generator output)")
    ap.add_argument("--out", type=Path, required=True, help="sft_train.jsonl to write")
    ap.add_argument("--suite", default=None, help="export only items whose suite equals this")
    ap.add_argument("--limit", type=int, default=0, help="export at most N rows (smoke)")
    args = ap.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    skipped_no_content = 0
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for line in args.items.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if args.suite and item.get("suite") != args.suite:
                continue
            gold_sql = item.get("gold_sql", "")
            if not gold_sql.strip():
                skipped_no_content += 1
                continue
            messages = [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "content": "```sql\n" + gold_sql + "\n```"},
            ]
            plan = item.get("plan")
            if plan:
                messages[1]["reasoning_content"] = plan
            fh.write(json.dumps({"messages": messages}, sort_keys=True) + "\n")
            n += 1
            if args.limit and n >= args.limit:
                break
    print(f"wrote {n} rows to {args.out}" + (f" (skipped {skipped_no_content} empty-gold)" if skipped_no_content else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
