"""Select the Base-Arm BoN prompt set from the SFT-unseen BIRD-train pool ([OP] pivot, Dec 6).

[OP]: "300-400 moderate/challenging BIRD-train prompts". BIRD's TRAIN split carries no difficulty
label, so difficulty is a PROXY calibrated on the 1,534 labelled dev items (Temp\\opencode\\img_rev\\
difficulty_proxy.py, Dec 6): a gold-SQL complexity score = 2*joins + aggregates + 2*GROUP BY + 2*HAVING
+ 2*subquery + 2*set-op + 2*window. On dev, score >= 4 is 69% moderate/challenging (base rate 40%),
>= 6 is 80%, < 2 is 93% simple. It is a ranking aid, not a label.

Selection (deterministic): pool rows ranked by score (desc), then prompt_chars (asc), then item_id;
rows with score >= --min-score first; at most --per-db-cap rows per database; databases larger than
--max-db-mb are skipped (staging cost), as are prompts over --max-prompt-chars. Every selected
database is sha256-verified against the item's own `db_sha256` BEFORE it is copied.

Writes a staging directory in the bon.sh contract:
    <out>/items_bon_base.jsonl     the selected rows (full ingest rows, unchanged)
    <out>/dbs/<db_id>.sqlite       byte-identical copies
    <out>/MANIFEST.json            sha256 of every file + the selection report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ITEMS_NAME = "items_bon_base.jsonl"


def complexity(sql: str) -> tuple[int, dict]:
    s = sql.upper()
    f = {
        "joins": len(re.findall(r"\bJOIN\b", s)),
        "aggs": len(re.findall(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", s)),
        "group": int(bool(re.search(r"\bGROUP BY\b", s))),
        "having": int(bool(re.search(r"\bHAVING\b", s))),
        "subq": int(len(re.findall(r"\bSELECT\b", s)) > 1),
        "setop": int(bool(re.search(r"\b(UNION|INTERSECT|EXCEPT)\b", s))),
        "window": int("OVER (" in s.replace("OVER(", "OVER (")),
    }
    return 2 * f["joins"] + f["aggs"] + 2 * f["group"] + 2 * f["having"] + 2 * f["subq"] + 2 * f["setop"] + 2 * f["window"], f


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(rows: list[dict], db_dir: Path, *, count: int, min_score: int, per_db_cap: int, max_db_bytes: int, max_prompt_chars: int, exclude: set[str] | None = None) -> tuple[list[dict], dict]:
    """Pure selection over scored rows; returns (selected, report).

    ``exclude`` drops item_ids an earlier set already used (a follow-up run adds prompts, never repeats them)."""
    exclude = exclude or set()
    scored = []
    for r in rows:
        s, f = complexity(r["gold_sql"])
        r["_complexity"] = s
        r["_features"] = f
        scored.append(r)
    eligible = [r for r in scored if r.get("prompt_chars", 0) <= max_prompt_chars and r["item_id"] not in exclude]
    too_long = sum(1 for r in scored if r["item_id"] not in exclude and r.get("prompt_chars", 0) > max_prompt_chars)
    excluded_here = sum(1 for r in scored if r["item_id"] in exclude)
    db_bytes: dict[str, int | None] = {}

    def size_of(db_id: str) -> int | None:
        if db_id not in db_bytes:
            p = db_dir / f"{db_id}.sqlite"
            db_bytes[db_id] = p.stat().st_size if p.is_file() else None
        return db_bytes[db_id]

    order = sorted(eligible, key=lambda r: (-r["_complexity"], r.get("prompt_chars", 0), r["item_id"]))
    chosen: list[dict] = []
    per_db: Counter = Counter()
    skipped_size = skipped_cap = 0
    for r in order:
        if r["_complexity"] < min_score:
            break  # sorted by score: nothing else qualifies
        size = size_of(r["db_id"])
        if size is None or size > max_db_bytes:
            skipped_size += 1
            continue
        if per_db[r["db_id"]] >= per_db_cap:
            skipped_cap += 1
            continue
        per_db[r["db_id"]] += 1
        chosen.append(r)
        if len(chosen) >= count:
            break
    score_hist = Counter(r["_complexity"] for r in chosen)
    report = {
        "pool_rows": len(rows),
        "rows_over_prompt_cap": too_long,
        "excluded_already_used": excluded_here,
        "min_score": min_score,
        "selected": len(chosen),
        "databases": len(per_db),
        "items_per_database": dict(sorted(per_db.items(), key=lambda kv: (-kv[1], kv[0]))),
        "skipped_db_too_large_or_missing": skipped_size,
        "skipped_per_db_cap": skipped_cap,
        "score_histogram_selected": {str(k): v for k, v in sorted(score_hist.items(), reverse=True)},
        "pool_score_ge_min": sum(1 for r in eligible if r["_complexity"] >= min_score),
        "unselected_score_ge_min_after_this": sum(1 for r in eligible if r["_complexity"] >= min_score) - len(chosen),
        "prompt_chars": {
            "min": min((r["prompt_chars"] for r in chosen), default=0),
            "median": sorted(r["prompt_chars"] for r in chosen)[len(chosen) // 2] if chosen else 0,
            "max": max((r["prompt_chars"] for r in chosen), default=0),
        },
        "by_domain": dict(Counter(r.get("domain") for r in chosen).most_common()),
        "with_evidence": sum(1 for r in chosen if r.get("evidence")),
        "db_bytes_total": sum(size_of(d) or 0 for d in per_db),
    }
    return chosen, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Select the Base-Arm BoN prompt set (unseen BIRD-train pool).")
    ap.add_argument("--pool", type=Path, required=True, help="items_bon_unseen.jsonl (pipeline/bon_prompt_split.py)")
    ap.add_argument("--db-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="staging dir (bon.sh contract: items_bon_base.jsonl + dbs/ + MANIFEST.json)")
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--min-score", type=int, default=4)
    ap.add_argument("--per-db-cap", type=int, default=40)
    ap.add_argument("--max-db-mb", type=int, default=200)
    ap.add_argument("--max-prompt-chars", type=int, default=14000)
    ap.add_argument("--exclude-items", action="append", type=Path, default=[], help="items files whose item_ids must not repeat (an earlier BoN set)")
    ap.add_argument("--items-name", default=ITEMS_NAME, help="file name for the selected rows inside the staging dir")
    args = ap.parse_args(argv)

    rows = [json.loads(l) for l in args.pool.open(encoding="utf-8") if l.strip()]
    exclude: set[str] = set()
    for path in args.exclude_items:
        exclude |= {json.loads(l)["item_id"] for l in path.open(encoding="utf-8") if l.strip()}
    chosen, report = select(rows, args.db_dir, count=args.count, min_score=args.min_score, per_db_cap=args.per_db_cap, max_db_bytes=args.max_db_mb * 1024 * 1024, max_prompt_chars=args.max_prompt_chars, exclude=exclude)

    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"refusing to write into a non-empty directory: {args.out}")
    (args.out / "dbs").mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for db_id in sorted({r["db_id"] for r in chosen}):
        src, dst = args.db_dir / f"{db_id}.sqlite", args.out / "dbs" / f"{db_id}.sqlite"
        digest = sha256(src)
        expected = {r["db_sha256"] for r in chosen if r["db_id"] == db_id}
        if expected != {digest}:
            raise SystemExit(f"DB sha256 mismatch for {db_id}: file {digest[:16]}… items {sorted(e[:16] for e in expected)}")
        shutil.copyfile(src, dst)
        if sha256(dst) != digest:
            raise SystemExit(f"copy of {db_id} is not byte-identical")
        files[f"dbs/{db_id}.sqlite"] = digest
    items_path = args.out / args.items_name
    with items_path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in chosen:
            out = {k: v for k, v in r.items() if not k.startswith("_")}
            out["complexity_score"] = r["_complexity"]
            fh.write(json.dumps(out, sort_keys=True, ensure_ascii=False) + "\n")
    files[args.items_name] = sha256(items_path)
    report["calibration"] = "dev (1,534 labelled): score>=4 -> 69% moderate/challenging (base rate 40%); >=6 -> 80%; <2 -> 93% simple"
    report["dbs_verified"] = len({r["db_id"] for r in chosen})
    manifest = {"files": files, "selection": report, "suite": "bon_base_prompts", "source": "BIRD-train, SFT-unseen under-cap pool (pipeline/bon_prompt_split.py)"}
    (args.out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    print(f"staged: {items_path} ({len(chosen)} items) + {len(files) - 1} DBs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
