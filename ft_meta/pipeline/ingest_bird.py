"""ft-meta lane: BIRD dev probe ingest ([OP] Path D approval, design §20).

Builds the stratified 60-item BIRD dev probe set ($0 — build only; the probe
run itself is the separate authorized spend):

- **Sources:** `birdsql/bird_sql_dev_20251106` dev JSON (the quality-reviewed
  release: 450 SQL / 182 question / 378 evidence / 86 difficulty revisions vs
  2023) + the OFFICIAL BIRD dev SQLite databases (`dev.zip` from
  bird-bench.oss-cn-beijing.aliyuncs.com, inner `dev_20240627/dev_databases.zip`;
  cross-verified 11/11 byte-identical to the `nlile/BIRD-bench` mirror).
- **card_games normalization:** the official card_games.sqlite is a WAL-mode
  image (`write_ver=2`) the locked deserialize path cannot open ("unable to
  open database file" — reproduced on official bytes; the other 10 DBs are
  write_ver=1 and deserialize cleanly). Normalization = file-open (WAL-capable)
  + `VACUUM INTO` -> clean write_ver=1 image; content equivalence verified
  (6/6 table row counts exact) and all 191 goldens re-QA'd against the
  normalized bytes (177 eligible: 12 row-cap + 2 vm-budget excluded by the
  locked caps). Provenance recorded in the MANIFEST.
- **Locked QA before the draw:** every golden runs through `execute_readonly`
  (authorizer whitelist, 5e7 VM-instruction budget, 10k row cap, native
  single-statement check); non-executable / over-budget / over-cap /
  empty-result items are excluded. Pool: 1,505/1,534 eligible.
- **Draw:** seed 707, difficulty-stratified — challenging 25 / moderate 25 /
  simple 10 ([OP] §19.4: moderate+challenging weighted; the simple tier is
  retained for band coverage). Within stratum: sorted by question_id,
  `rng.sample` without replacement. Deterministic (double-run byte-identical).
- **Prompt contract (§5.1 locked preamble)** + real schema DDL (sqlite_master
  `sql` text, preserving BIRD's original backtick quoting) + 3 sample rows per
  table (rowid order; values truncated to 60 chars) + BIRD evidence notes
  (part of the task semantics — the official EX eval includes them) + question.
- **`ordered` is stamped FALSE for every BIRD item (documented deviation):**
  on real DBs the ORDER BY tie structure is uncontrollable, and an ordered
  compare would recreate the v1 tie-order artifact class (design §16.6);
  BIRD's official EX metric is result-set-based. Multiset compare of
  position-aligned tuples is the fair locked-compatible choice; single-row
  (LIMIT) golds are unaffected. The §17 permutation amendment is ood_real-only
  per [OP] decision 3 and is NOT applied here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

from sql_verifier import execute_readonly

# Time-dependent gold patterns (the bird-707-0007 discovery, design §20.6): a
# gold whose rows drift with wall-clock time (julianday('now'), CURRENT_TIMESTAMP,
# random()) is not reproducible as pinned and is unfair to models that compute
# the same now-based value at job time. SHARED with ingest_bird_train.py, which
# applies it as a HARD filter (training targets must be time-stable). The frozen
# seed-707 probe set keeps its default-OFF behavior (byte-reproducibility).
TIME_PATTERNS = [
    (re.compile(r"'now'", re.IGNORECASE), "'now'"),
    (re.compile(r"\bCURRENT_DATE\b", re.IGNORECASE), "CURRENT_DATE"),
    (re.compile(r"\bCURRENT_TIMESTAMP\b", re.IGNORECASE), "CURRENT_TIMESTAMP"),
    (re.compile(r"\brandom\s*\(\s*\)", re.IGNORECASE), "random()"),
]


def scan_timed_gold(sql: str) -> list[str]:
    """Labels of every wall-clock/random pattern found in a gold SQL (empty = clean)."""
    return [label for rx, label in TIME_PATTERNS if rx.search(sql)]

DEV1106_LICENSE = {
    "dataset": "CC BY-SA 4.0 (BIRD-SQL official license since 2024-04-27; the paper datasheet's CC BY-NC 4.0 was superseded)",
    "citation": "Li et al., 'Can LLM Already Serve as A Database Interface? A BIg Bench for Large-Scale Database Grounded Text-to-SQLs', NeurIPS 2023 (BIRD-SQL)",
    "sources": [
        "birdsql/bird_sql_dev_20251106 (HF dataset; quality-reviewed dev JSON — questions/SQL/evidence)",
        "official dev.zip: https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip (inner dev_20240627/dev_databases.zip — the SQLite DBs)",
        "nlile/BIRD-bench (HF mirror; cross-verified 11/11 DB byte-identical to the official zip)",
    ],
    "modifications": [
        "stratified 60-item draw only — questions, evidence, and gold SQL are UNMODIFIED",
        "card_games.sqlite: VACUUM INTO normalization from the official bytes (WAL-mode image incompatible with the locked deserialize path; content-verified 6/6 table row counts; 177/191 goldens re-QA'd against the normalized image)",
    ],
    "redistribution": "staged in the private RoosterCogburn77/halo-ft-meta bucket under CC BY-SA 4.0 with this attribution block",
}

PREAMBLE = (
    "Target dialect: SQLite 3. Write exactly one read-only SQL query as your answer, "
    "inside exactly one ```sql fenced block."
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render_val(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, str):
        s = v if len(v) <= 60 else v[:60] + "…"
        return "'" + s.replace("'", "''") + "'"
    return repr(v)


def normalize_card_games(src: Path) -> tuple[bytes, dict]:
    """WAL-mode official image -> VACUUM INTO clean image (deterministic on the
    same SQLite build). Returns (normalized_bytes, provenance); the official
    bytes on disk are never mutated (VACUUM INTO runs on a temp copy)."""
    db_bytes = src.read_bytes()
    con = sqlite3.connect(":memory:")
    try:
        con.deserialize(db_bytes)
        con.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
        return db_bytes, {"normalized": False, "note": "official bytes deserialize cleanly"}
    except sqlite3.Error:
        pass
    finally:
        try:
            con.close()
        except Exception:  # noqa: BLE001
            pass
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "card_games.sqlite"
        shutil.copyfile(src, work)
        con2 = sqlite3.connect(f"file:{work}?mode=rw", uri=True)
        out = Path(td) / "card_games_normalized.sqlite"
        con2.execute("VACUUM INTO '{}'".format(str(out).replace("'", "''")))
        con2.close()
        norm = out.read_bytes()
    return norm, {
        "normalized": True,
        "method": "file-open (WAL-capable) + VACUUM INTO from an unmutated temp copy of the official bytes",
        "official_sha256": sha256_bytes(db_bytes),
        "normalized_sha256": sha256_bytes(norm),
        "reason": "official card_games.sqlite is a WAL-mode image (write_ver=2); the locked deserialize path cannot open it ('unable to open database file'); all 10 other DBs are write_ver=1 and need no normalization",
    }


def render_item_prompt(ddls, samples, colnames, evidence, question) -> str:
    """The locked probe-contract prompt (design §20.3). SHARED with
    ingest_bird_train.py and build_sft_dataset.py — training prompts must render
    identically to the probe prompts the model is evaluated against. Refactor is
    output-byte-identical to the pre-refactor inline block (verified by a
    double-run hash against the staged dataset pin)."""
    lines = [PREAMBLE, "", "Database schema:"]
    lines.extend(sql + ";" for _name, sql in ddls)
    lines.append("")
    lines.append("Sample rows (first 3 rows of each table, in rowid order; NULL means SQL NULL):")
    for name, _sql in ddls:
        cols = colnames.get(name, [])
        rendered = "; ".join(
            "(" + ", ".join(f"{c}={render_val(v)}" for c, v in zip(cols, row)) + ")"
            for row in samples.get(name, [])
        )
        lines.append(f"{name}: {rendered}")
    evidence = str(evidence or "").strip()
    if evidence:
        lines.append("")
        lines.append(f"External knowledge: {evidence}")
    lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dev-json", type=Path, required=True, help="birdsql/bird_sql_dev_20251106 dev JSON")
    ap.add_argument("--dbs-dir", type=Path, required=True, help="directory of official per-DB .sqlite files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=707)
    ap.add_argument("--draw", default="challenging:25,moderate:25,simple:10", help="stratum:count pairs")
    ap.add_argument(
        "--exclude-timed-golds",
        action="store_true",
        help="exclude golds containing wall-clock/random patterns (the bird-707-0007 "
        "defect class, design §20.6). Default OFF preserves the frozen seed-707 "
        "set's byte-reproducibility; future clean draws should pass this.",
    )
    args = ap.parse_args(argv)

    rows = json.load(open(args.dev_json, encoding="utf-8"))
    print(f"dev-1106 items: {len(rows)}")
    draw = {}
    for part in args.draw.split(","):
        k, v = part.split(":")
        draw[k.strip()] = int(v)

    # --- load + normalize DB bytes (once per DB) ---------------------------------
    db_ids = sorted({r["db_id"] for r in rows})
    db_bytes: dict[str, bytes] = {}
    provenance: dict[str, dict] = {}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "dbs").mkdir(exist_ok=True)
    for db_id in db_ids:
        src = args.dbs_dir / f"{db_id}.sqlite"
        if db_id == "card_games":
            data, prov = normalize_card_games(src)
            provenance[db_id] = prov
            print(f"card_games: normalized={prov['normalized']}")
        else:
            data = src.read_bytes()
        db_bytes[db_id] = data

    # --- locked QA of every golden (single shared code path) ---------------------
    eligible: list[dict] = []
    qa_reasons: Counter = Counter()
    t0 = time.time()
    for r in rows:
        if args.exclude_timed_golds and scan_timed_gold(r["SQL"]):
            qa_reasons["timed-gold-excluded"] += 1
            continue
        v = execute_readonly(db_bytes[r["db_id"]], r["SQL"])
        if not v.passed:
            qa_reasons[v.reason] += 1
            continue
        if not v.rows:
            qa_reasons["empty-result"] += 1
            continue
        eligible.append({**r, "_gold": v})
    qa_secs = round(time.time() - t0, 1)
    print(f"QA: {len(eligible)}/{len(rows)} eligible in {qa_secs}s | exclusions: {dict(qa_reasons)}")

    # --- stratified draw ----------------------------------------------------------
    rng = random.Random(args.seed)
    by_stratum: dict[str, list[dict]] = {}
    for it in eligible:
        by_stratum.setdefault(str(it.get("difficulty")), []).append(it)
    drawn: list[dict] = []
    draw_record = {}
    for stratum, count in draw.items():
        pool = sorted(by_stratum.get(stratum, []), key=lambda x: x["question_id"])
        if len(pool) < count:
            print(f"WARNING: stratum {stratum} pool {len(pool)} < requested {count}", file=sys.stderr)
        picked = rng.sample(pool, min(count, len(pool)))
        draw_record[stratum] = {"pool": len(pool), "drawn": len(picked)}
        drawn.extend(picked)
    drawn.sort(key=lambda x: (str(x["difficulty"]), x["question_id"]))
    print(f"drawn: {len(drawn)} items | {draw_record}")

    # --- render prompts + items ----------------------------------------------------
    schema_cache: dict[str, tuple[list[tuple[str, str]], dict[str, list[tuple]], dict[str, list[str]]]] = {}
    for db_id, data in db_bytes.items():
        con = sqlite3.connect(":memory:")
        con.deserialize(data)
        ddls = [
            (name, sql)
            for name, sql in con.execute(
                "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        samples: dict[str, list[tuple]] = {}
        colnames: dict[str, list[str]] = {}
        for name, _sql in ddls:
            cur = con.execute(f'SELECT * FROM "{name}" LIMIT 3')
            colnames[name] = [d[0] for d in cur.description] if cur.description else []
            samples[name] = cur.fetchall()
        con.close()
        schema_cache[db_id] = (ddls, samples, colnames)

    items = []
    for i, it in enumerate(drawn):
        db_id = it["db_id"]
        ddls, samples, colnames = schema_cache[db_id]
        evidence = str(it.get("evidence") or "").strip()
        prompt = render_item_prompt(ddls, samples, colnames, evidence, it["question"])
        gold = it["_gold"]
        items.append(
            {
                "item_id": f"bird-{args.seed}-{i:04d}",
                "suite": "bird",
                "band": "bird",
                "subfamily": str(it.get("difficulty")),
                "difficulty": str(it.get("difficulty")),
                "db_id": db_id,
                "domain": f"bird:{db_id}",
                "question_id": it["question_id"],
                "question": it["question"],
                "evidence": evidence,
                "prompt": prompt,
                "prompt_chars": len(prompt),
                "gold_sql": it["SQL"],
                "gold_rows": [list(r) for r in gold.rows],
                "ordered": False,  # documented deviation (module docstring): real-DB tie structure is uncontrollable
                "tables": [name for name, _sql in ddls],
                "db_file": f"dbs/{db_id}.sqlite",
                "db_sha256": sha256_bytes(db_bytes[db_id]),
            }
        )

    # --- write dataset -------------------------------------------------------------
    used_dbs = sorted({it["db_file"] for it in items})
    for db_file in used_dbs:
        db_id = Path(db_file).stem  # logical db id (card_games bytes are already normalized)
        (args.out / db_file).write_bytes(db_bytes[db_id])
    items_path = args.out / "items.jsonl"
    with items_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in items:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    files = {rec["db_file"]: sha256_file(args.out / rec["db_file"]) for rec in items}
    files["items.jsonl"] = sha256_file(items_path)
    manifest = {
        "generator": "ft_meta/pipeline/ingest_bird.py (BIRD dev probe ingest)",
        "suite": "bird",
        "source_dev_json": "birdsql/bird_sql_dev_20251106 data/dev_20251106-00000-of-00001.json",
        "source_db_zip": "official dev.zip (bird-bench.oss-cn-beijing.aliyuncs.com) inner dev_20240627/dev_databases.zip; mirror cross-check 11/11 byte-identical",
        "seed": args.seed,
        "draw": draw_record,
        "draw_rule": "difficulty-stratified rng.sample without replacement within each stratum (sorted by question_id); seed-707 default",
        "n_items": len(items),
        "qa": {"n_source": len(rows), "n_eligible": len(eligible), "exclusions": dict(qa_reasons)},
        # NOTE: no wall-clock fields in the manifest — qa_secs is console-only;
        # a nondeterministic field inside the hashed manifest broke the
        # dataset_sha256 pin across rebuilds (caught by the double-run gate).
        "pool_by_difficulty": dict(Counter(str(it.get("difficulty")) for it in eligible)),
        "ordered_semantics": "ordered=False for all BIRD items (documented deviation, module docstring): multiset compare of position-aligned tuples; the §17 permutation amendment is ood_real-only",
        "card_games_provenance": provenance.get("card_games"),
        "license": DEV1106_LICENSE,
        "files": files,
    }
    manifest["dataset_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (args.out / "MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({k: manifest[k] for k in ("seed", "n_items", "qa", "pool_by_difficulty")}, sort_keys=True))
    print(f"dataset_sha256={manifest['dataset_sha256']}")
    max_chars = max(it["prompt_chars"] for it in items)
    print(f"max prompt_chars: {max_chars} (~{max_chars // 3.5:.0f} est. tokens; context budget = 8192 - 4096 completion)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
