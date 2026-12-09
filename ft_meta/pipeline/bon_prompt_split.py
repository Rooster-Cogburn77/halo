"""Stage-2 BoN prompt pool: the SFT-UNSEEN under-cap BIRD-train items ([OP] catch 3, design §22.8).

Stage-1's builder drew ``stride_subsample(pool, 4000)`` from the 6,722 under-cap BIRD-train items. This
rebuilds that draw with the builder's own function and PROVES the split against the staged mixture
instead of trusting the arithmetic. An item is SEEN iff its FULL ``prompt`` (schema + question +
evidence — the SFT user message is that string verbatim) occurs in a staged ``sft_train.jsonl`` user
message. Proof by question text alone is wrong in both directions: schemas that quote identifiers
defeat a table check, and BIRD-train holds duplicate question texts.

Findings written to ``report.json`` (first run, Dec 6): seen-by-prompt = 4,004 = the 4,000 selected
items + 4 UNSELECTED items whose prompt is byte-identical to a trained one (BIRD-train duplicates) ->
those 4 are not fresh. 4 further unselected items share only the question TEXT with a trained item on
a different prompt; they are flagged ``question_seen_in_sft`` for the Stage-2 draw to deprioritize.

Outputs (``--out-dir``, pure LF):
  items_bon_unseen.jsonl   the strictly unseen items (pool minus seen-by-prompt), full ingest rows,
                           plus ``question_seen_in_sft``
  report.json              counts, the proof, per-DB profile (items + DB bytes via ``--db-dir``), and a
                           smallest-DBs-first cumulative table for drawing 1,000-1,200 prompts

No model, no DB read, no network. ``$0``. Exit 1 unless selected == the seen set minus exact
duplicates AND every selected item is seen.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def stride_subsample(items: list[dict], target: int) -> list[dict]:
    """Byte-for-byte the builder's function (pipeline/build_sft_dataset.py), so the draw is the same one."""
    n = len(items)
    if n <= target:
        return list(items)
    if target <= 1:
        return [items[0]]
    idx = sorted({round(i * (n - 1) / (target - 1)) for i in range(target)})
    return [items[i] for i in idx]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage-2 BoN pool: the SFT-unseen under-cap BIRD-train items.")
    ap.add_argument("--bird-train", type=Path, required=True, help="ingest_bird_train.py items_train.jsonl")
    ap.add_argument("--sft", type=Path, required=True, help="the staged sft_train.jsonl (messages schema)")
    ap.add_argument("--max-bird-train", type=int, default=4000, help="the builder's --max-bird-train")
    ap.add_argument("--db-dir", type=Path, default=None, help="dir holding <db_id>.sqlite, for the byte profile")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    rows = load_jsonl(args.bird_train)
    pool = [it for it in rows if not it.get("over_cap")]
    selected = stride_subsample(pool, args.max_bird_train)
    selected_ids = {it["item_id"] for it in selected}

    # --- the proof: which pool items does the staged mixture actually contain (full prompt)? ---
    users = [next(m["content"] for m in row["messages"] if m["role"] == "user") for row in load_jsonl(args.sft)]
    big = "\n".join(users)
    seen_prompt = {it["item_id"] for it in pool if it["prompt"] in big}
    seen_question = {it["item_id"] for it in pool if it["question"] in big}
    exact_duplicates = sorted(seen_prompt - selected_ids)  # trained content under another item id
    unseen = [it for it in pool if it["item_id"] not in seen_prompt]
    for it in unseen:
        it["question_seen_in_sft"] = it["item_id"] in seen_question
    proof = {
        "method": "full prompt string (schema + question + evidence) occurs in a staged SFT user message",
        "sft_user_messages": len(users),
        "every_selected_item_is_seen": selected_ids <= seen_prompt,
        "selected_not_seen": sorted(selected_ids - seen_prompt)[:10],
        "seen_by_prompt": len(seen_prompt),
        "seen_minus_selected": exact_duplicates,
        "unseen": len(unseen),
        "unseen_with_question_text_seen": sorted(it["item_id"] for it in unseen if it["question_seen_in_sft"]),
    }

    # --- profile of the unseen pool ---
    per_db: dict[str, dict] = defaultdict(lambda: {"items": 0, "bytes": None, "db_file": None})
    for it in unseen:
        entry = per_db[it["db_id"]]
        entry["items"] += 1
        if entry["bytes"] is None and args.db_dir is not None:
            candidate = args.db_dir / f"{it['db_id']}.sqlite"
            if candidate.is_file():
                entry["bytes"] = candidate.stat().st_size
            entry["db_file"] = str(candidate)
    profile = sorted(({"db_id": db, **vals} for db, vals in per_db.items()), key=lambda e: (e["bytes"] is None, e["bytes"] or 0))
    cumulative, running_items, running_bytes = [], 0, 0
    for entry in profile:
        if entry["bytes"] is None:
            continue
        running_items += entry["items"]
        running_bytes += entry["bytes"]
        cumulative.append({"dbs": len(cumulative) + 1, "items": running_items, "bytes": running_bytes})
    cover = {str(n): next((c for c in cumulative if c["items"] >= n), None) for n in (1000, 1200)}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_items = args.out_dir / "items_bon_unseen.jsonl"
    with out_items.open("w", encoding="utf-8", newline="\n") as fh:
        for it in unseen:
            fh.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")

    prompt_chars = sorted(it.get("prompt_chars", 0) for it in unseen)
    report = {
        "source_items": str(args.bird_train),
        "source_rows": len(rows),
        "over_cap": sum(1 for it in rows if it.get("over_cap")),
        "under_cap_pool": len(pool),
        "max_bird_train": args.max_bird_train,
        "selected_for_sft": len(selected),
        "proof_against_staged_mixture": proof,
        "unseen_by_db": {e["db_id"]: e["items"] for e in profile},
        "unseen_db_count": len(profile),
        "unseen_by_domain": dict(Counter(it.get("domain") for it in unseen)),
        "unseen_prompt_chars": {"p50": prompt_chars[len(prompt_chars) // 2] if prompt_chars else 0, "max": prompt_chars[-1] if prompt_chars else 0},
        "db_profile_smallest_first": profile,
        "smallest_dbs_first_coverage": cover,
        "out_items": str(out_items),
        "held": "STAGE-2 IS HELD for [OP]'s go. The 1,200 seed-911 B5 items are all inside the SFT mixture; 'fresh B5' must come from another seed.",
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("under_cap_pool", "selected_for_sft", "proof_against_staged_mixture", "unseen_db_count", "smallest_dbs_first_coverage")}, sort_keys=True))
    ok = proof["every_selected_item_is_seen"] and len(unseen) == len(pool) - len(seen_prompt)
    print("BON_SPLIT_PROOF:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
