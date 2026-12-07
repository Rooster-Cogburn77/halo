"""Export verified parametric items.jsonl into Nemotron-H SFT messages JSONL (preserving reasoning_content)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verifier_dispatch import verify_completion


def export_sft(items_path: Path, out_path: Path) -> dict[str, object]:
    lines = [ln for ln in items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_rows: list[str] = []
    for ln in lines:
        item = json.loads(ln)
        rc = str(item.get("gold_reasoning", "")).strip()
        content = str(item.get("gold_content", "")).strip()
        if not rc:
            raise ValueError(f"{item['item_id']} missing non-empty gold_reasoning (empty <think></think> banned)")
        v = verify_completion(item, content)
        if not v.passed:
            raise ValueError(f"{item['item_id']} gold_content failed verifier: {v}")
        row = {
            "item_id": item["item_id"],
            "band": item.get("band", ""),
            "domain": item.get("domain", ""),
            "messages": [
                {"role": "user", "content": item["prompt"]},
                {"role": "assistant", "reasoning_content": rc, "content": content},
            ],
        }
        out_rows.append(json.dumps(row, ensure_ascii=False) + "\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(out_rows).encode("utf-8")
    out_path.write_bytes(raw)
    return {
        "rows": len(out_rows),
        "out_path": str(out_path),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export items.jsonl to Nemotron-H SFT messages JSONL.")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    info = export_sft(args.items, args.out)
    print(json.dumps(info, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
