"""ft-meta lane: Stage-1 SFT dataset builder ([OP] packet item 2, design §21).

Assembles the deterministic Stage-1 SFT mixture from the $0-built sources:

  - BIRD-train (ingest_bird_train.py output — QA-passed, time-gold-excluded,
    zero-overlap-asserted at ingest; the builder re-asserts dev-DB absence)
  - B5 birdstyle synthetic (evidence + dirty semantics; zero-overlap by
    construction)
  - B1-B3 train (frozen generator families)
  - B4 v3 train MINUS the held-out subfamilies (temporal_cohort/reldiv —
    [OP] decision-1 item 6; the builder RE-ASSERTS their absence)

Every row carries a deterministic SYNTHESIZED plan trace (reasoning_content)
derived from the item's own gold structure + evidence — no model-generated
traces, no HF calls ($0 boundary) — and fenced-sql content with zero inline
thinking tokens. The builder emits export_sft.py-compatible enriched items and
runs the exporter, then the checks:

  (b) attended-token share: the kit trains the whole assistant turn
      (halo/data/completion_spans.py:59-62 — "a turn the template writes in
      segments trains whole (Muse Glimmer closes the reasoning ...)"); this
      builder reports the payload-vs-marker share inside the turn (estimate;
      token-level exactness rides validate_sft_template.py + the in-container
      preflight, pending [OP]'s tokenizer-fetch authorization for exact LOCAL
      token counts).
  (c) p50/p95/max estimated lengths (chars / 3.0 conservative) vs max_length.
  (d) 100% gold verification: LIVE re-verification for every synthetic/band
      item; for the BIRD-train component the ingest QA is the guarantee (same
      locked execute_readonly, same DB bytes, SHA-recorded) PLUS a deterministic
      stride re-verification (--verify-stride, default every 25th).
  (e) zero overlap vs BIRD-dev (dev-1106 questions + DEV_11 DBs), Spider
      ood_real questions, and the B4-v2/v3 probe sets (questions + db SHAs);
      holdout-subfamily absence in the B4 component.

Check (a) (template rendering) lives in validate_sft_template.py — it needs
jinja2, which is present in the SYSTEM python, not the halo venv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

from ingest_bird_train import DEV_11, norm_question
from sql_verifier import execute_readonly, verify_item

HOLDOUT_DEFAULT = ("temporal_cohort", "reldiv")
TABLE_RE = re.compile(r"(?:FROM|JOIN)\s+[`\"\[]?(\w+)", re.IGNORECASE)
AGG_MARKERS = ("SUM(", "COUNT(", "AVG(", "MIN(", "MAX(", "ROUND(", "DENSE_RANK", "ROW_NUMBER", "LAG(", "LEAD(")


def synthesize_plan(item: dict) -> str:
    """Deterministic teaching trace from the item's OWN gold structure +
    evidence (design §5.2 'generator plan traces' — no model-generated text,
    no external content; zero-overlap by construction)."""
    sql = item["gold_sql"]
    up = sql.upper()
    tables: list[str] = []
    for m in TABLE_RE.finditer(sql):
        t = m.group(1)
        if t not in tables and t.lower() not in ("select",):
            tables.append(t)
    parts = [f"Plan: read the schema, then answer against {', '.join(tables) if tables else 'the given tables'}."]
    if len(tables) > 1:
        parts.append("Join the tables on the key columns the question's paths state.")
    if item.get("evidence"):
        parts.append("Apply the external-knowledge definition exactly as written before filtering or aggregating.")
    if "WHERE" in up:
        parts.append("Filter rows with the conditions the question specifies.")
    aggs = sorted({a for a in AGG_MARKERS if a in up})
    if aggs:
        parts.append("Compute the required aggregates/windows: " + ", ".join(aggs) + ".")
    if "GROUP BY" in up:
        parts.append("Group by the columns the question names.")
    if "EXCEPT" in up or "INTERSECT" in up or "UNION" in up:
        parts.append("Combine the sets with the set operation the question specifies.")
    if "ORDER BY" in up:
        parts.append("Order the result exactly as the question specifies.")
    if "LIMIT" in up:
        parts.append("Apply the row limit the question states.")
    parts.append("Return one query with the output columns and ordering the question states.")
    return " ".join(parts)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def stride_subsample(items: list[dict], target: int) -> list[dict]:
    """Deterministic even spread over the (sorted) input order."""
    n = len(items)
    if n <= target:
        return list(items)
    if target <= 1:
        return [items[0]]
    idx = sorted({round(i * (n - 1) / (target - 1)) for i in range(target)})
    return [items[i] for i in idx]


def fenced(gold_sql: str) -> str:
    return f"```sql\n{gold_sql}\n```"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bird-train", type=Path, required=True)
    ap.add_argument("--bird-train-dbs", type=Path, required=True)
    ap.add_argument("--birdstyle", type=Path, required=True, help="B5 items.jsonl")
    ap.add_argument("--birdstyle-dbs", type=Path, required=True)
    ap.add_argument("--bands-train", type=Path, required=True, help="B1-B3 items.jsonl")
    ap.add_argument("--bands-dbs", type=Path, required=True)
    ap.add_argument("--b4-train", type=Path, required=True, help="B4 v3 train items.jsonl (holdout excluded at generation)")
    ap.add_argument("--b4-dbs", type=Path, required=True)
    ap.add_argument("--protected-dev-json", type=Path, required=True)
    ap.add_argument("--protected-spider-items", type=Path, required=True)
    ap.add_argument("--protected-b4-probe", action="append", type=Path, default=[], help="B4 v2/v3 probe items.jsonl (repeatable)")
    ap.add_argument("--holdout-subfamilies", default=",".join(HOLDOUT_DEFAULT))
    ap.add_argument("--prompt-char-cap", type=int, default=14000)
    ap.add_argument("--max-bird-train", type=int, default=4000)
    ap.add_argument("--max-b1b3", type=int, default=1000)
    ap.add_argument("--max-b4", type=int, default=750)
    ap.add_argument("--verify-stride", type=int, default=25)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"prompt_char_cap": args.prompt_char_cap}
    holdout = {s.strip() for s in args.holdout_subfamilies.split(",") if s.strip()}

    # --- load + cap + subsample ---------------------------------------------------
    sources: dict[str, tuple[list[dict], Path]] = {}
    bird = load_jsonl(args.bird_train)
    bird = [it for it in bird if not it.get("over_cap")]
    sources["bird_train"] = (stride_subsample(bird, args.max_bird_train), args.bird_train_dbs)
    b5 = [it for it in load_jsonl(args.birdstyle) if it.get("prompt_chars", 0) <= args.prompt_char_cap]
    sources["birdstyle"] = (b5, args.birdstyle_dbs)
    b13 = [it for it in load_jsonl(args.bands_train) if it.get("prompt_chars", 0) <= args.prompt_char_cap]
    sources["bands"] = (stride_subsample(b13, args.max_b1b3), args.bands_dbs)
    b4 = [it for it in load_jsonl(args.b4_train) if it.get("prompt_chars", 0) <= args.prompt_char_cap]
    sources["b4"] = (stride_subsample(b4, args.max_b4), args.b4_dbs)
    report["component_counts"] = {k: len(v[0]) for k, v in sources.items()}
    report["component_counts_after_cap"] = {k: len(v[0]) for k, v in sources.items()}

    # --- holdout re-assertion (B4 component) ---------------------------------------
    holdout_hits = [it["item_id"] for it in sources["b4"][0] if it.get("subfamily") in holdout]
    report["holdout_absence"] = {"violations": len(holdout_hits), "sample": holdout_hits[:5]}
    if holdout_hits:
        print(f"FATAL holdout violation in B4 component: {holdout_hits[:5]}", file=sys.stderr)
        return 2

    # --- (e) zero overlap: FATAL leakage classes + dedupe-filtered template collisions ---
    # FATAL (true leakage): any component question in dev-1106 / Spider; BIRD-train
    # DBs in DEV_11; B4 component db_sha in the probe DBs; holdout subfamilies.
    # DEDUPE-FILTER (template collisions, not answer leakage): train questions whose
    # TEXT matches a protected probe set (B4-v2/v3 + B1-B3 probe items). Different
    # seeds -> different DB data, so no answer can leak — but the competition checks
    # train/eval overlap, so colliding text is dropped and counted per subfamily.
    dev = json.load(open(args.protected_dev_json, encoding="utf-8"))
    dev_q = {norm_question(r["question"]) for r in dev}
    spider = load_jsonl(args.protected_spider_items)
    spider_q = {norm_question(r["question"]) for r in spider}
    probe_q: set[str] = set()
    probe_db: set[str] = set()
    for p in args.protected_b4_probe:
        for it in load_jsonl(p):
            probe_q.add(norm_question(it["question"]))
            probe_db.add(it.get("db_sha256", ""))
    overlap_fatal = Counter()
    dedup_dropped = Counter()
    dedup_detail = Counter()
    hits = []
    for comp in list(sources):
        kept = []
        for it in sources[comp][0]:
            nq = norm_question(it["question"])
            fatal = False
            if nq in dev_q:
                overlap_fatal[f"{comp}:dev_question"] += 1
                hits.append((comp, "dev_question", it["item_id"]))
                fatal = True
            if nq in spider_q:
                overlap_fatal[f"{comp}:spider_question"] += 1
                hits.append((comp, "spider_question", it["item_id"]))
                fatal = True
            if comp == "bird_train" and it["db_id"] in DEV_11:
                overlap_fatal["bird_train:dev_db"] += 1
                hits.append((comp, "dev_db", it["item_id"]))
                fatal = True
            if comp == "b4" and it.get("db_sha256") in probe_db:
                overlap_fatal["b4:b4probe_db"] += 1
                hits.append((comp, "b4probe_db", it["item_id"]))
                fatal = True
            if fatal:
                continue
            if nq in probe_q:
                dedup_dropped[comp] += 1
                dedup_detail[f"{comp}:{it.get('subfamily') or it.get('band')}"] += 1
                continue
            kept.append(it)
        sources[comp] = (kept, sources[comp][1])
    report["zero_overlap"] = {"fatal": dict(overlap_fatal) or "clean", "dedup_dropped": dict(dedup_dropped) or "none", "dedup_by_subfamily": dict(dedup_detail) or "none"}
    report["component_counts_after_dedupe"] = {k: len(v[0]) for k, v in sources.items()}
    if overlap_fatal:
        report["overlap_hits_sample"] = hits[:20]
        print(f"FATAL zero-overlap violation: {dict(overlap_fatal)}; sample: {hits[:5]}", file=sys.stderr)
        (args.out_dir / "builder_report.json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
        return 2

    # --- (d) gold verification -------------------------------------------------------
    verify_fail = Counter()
    verified = 0
    for comp, (items, dbs) in sources.items():
        if comp == "bird_train":
            sample = items[:: max(1, args.verify_stride)]
            for it in sample:
                db = (dbs / it["db_file"]).read_bytes()
                v = verify_item(db, fenced(it["gold_sql"]), it["gold_rows"], ordered=it["ordered"], gold_sql=it["gold_sql"])
                verified += 1
                if not v.passed:
                    verify_fail[f"{comp}:{it['item_id']}"] += 1
            report["bird_train_guarantee"] = {
                "basis": "ingest QA (locked execute_readonly, SHA-recorded) + stride re-verification",
                "stride": args.verify_stride,
                "stride_verified": len(sample),
            }
        else:
            for it in items:
                db = (dbs / it["db_file"].split("/")[-1]).read_bytes()
                v = verify_item(db, fenced(it["gold_sql"]), it["gold_rows"], ordered=it["ordered"], gold_sql=it["gold_sql"])
                verified += 1
                if not v.passed:
                    verify_fail[f"{comp}:{it['item_id']}"] += 1
    report["gold_verification"] = {"verified_live": verified, "failures": dict(verify_fail) or "none"}
    if verify_fail:
        print(f"FATAL gold verification failures: {list(verify_fail)[:5]}", file=sys.stderr)
        return 2

    # --- plans + enriched items + exporter -------------------------------------------
    enriched: list[dict] = []
    plan_lens: list[int] = []
    for comp, (items, _dbs) in sources.items():
        for it in items:
            plan = synthesize_plan(it)
            plan_lens.append(len(plan))
            row = dict(it)
            row["plan"] = plan
            row["component"] = comp
            enriched.append(row)
    plan_lens.sort()

    def pct(vals: list[int], p: float) -> int:
        return vals[min(int(len(vals) * p), len(vals) - 1)] if vals else 0

    enriched_path = args.out_dir / "sft_src_items.jsonl"
    with enriched_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in enriched:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    sft_path = args.out_dir / "sft_train.jsonl"
    r = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "export_sft.py"), "--items", str(enriched_path), "--out", str(sft_path)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        print(f"FATAL export_sft failed: {r.stderr[:400]}", file=sys.stderr)
        return 2
    report["export_sft"] = r.stdout.strip()

    # --- (b)+(c) length + attended-share estimates ------------------------------------
    # per-row pairs stay paired; each list is sorted for its own percentiles
    pairs = sorted(
        (it.get("prompt_chars", len(it["prompt"])), pl + len(fenced(it["gold_sql"])) + 88)
        for it, pl in zip(enriched, plan_lens)
    )  # 88 = marker chars/turn
    prompt_chars = [p for p, _c in pairs]
    completion_chars = [c for _p, c in pairs]
    total_chars = [p + c for p, c in pairs]
    est = lambda v: round(v / 3.0)  # conservative chars-per-token divisor (overestimates tokens)
    report["lengths_est_tokens"] = {
        "prompt": {"p50": est(pct(prompt_chars, 0.5)), "p90": est(pct(prompt_chars, 0.9)), "max": est(max(prompt_chars))},
        "completion": {"p50": est(pct(completion_chars, 0.5)), "p90": est(pct(completion_chars, 0.9)), "max": est(max(completion_chars))},
        "total": {"p50": est(pct(total_chars, 0.5)), "p90": est(pct(total_chars, 0.9)), "max": est(max(total_chars))},
        "note": "chars/3.0 conservative estimate; EXACT tokenization pending [OP]'s tokenizer-fetch authorization (boundary: no HF API calls) + enforced in-container by the sft.sh preflight",
    }
    shares = [c - 88 for c in completion_chars]  # payload within the assistant turn (plan + fenced sql)
    share_pct = [100.0 * s / c for s, c in zip(shares, completion_chars)]
    share_pct.sort()
    report["attended_share_est"] = {
        "payload_within_assistant_turn_pct": {"p5": round(share_pct[int(len(share_pct) * 0.05)], 2), "p50": round(pct(share_pct, 0.5), 2), "min": round(share_pct[0], 2)},
        "basis": "kit trains the whole assistant turn (completion_spans.py:59-62); payload = plan + fenced sql; markers ~88 chars/turn; token-level exactness pending tokenizer",
    }
    report["plan_chars"] = {"min": plan_lens[0], "p50": pct(plan_lens, 0.5), "p90": pct(plan_lens, 0.9), "max": plan_lens[-1]}
    report["components"] = report.pop("component_counts")
    report["items_sha256"] = hashlib.sha256(enriched_path.read_bytes()).hexdigest()
    report["sft_train_sha256"] = hashlib.sha256(sft_path.read_bytes()).hexdigest()
    (args.out_dir / "builder_report.json").write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("components", "lengths_est_tokens", "attended_share_est", "gold_verification", "zero_overlap")}, sort_keys=True)[:1200])
    print(f"sft rows: {sft_path.read_text(encoding='utf-8').count(chr(10))} -> {sft_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
