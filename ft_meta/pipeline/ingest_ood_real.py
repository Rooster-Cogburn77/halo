"""ft-meta lane: Spider 1.0 dev ingestion for the `ood_real` eval-only suite.

Design of record: PHASE1_DESIGN.md v2.3 §5.4 (V11 result block) — `[OP]`
confirmed Spider 1.0 dev = PRIMARY on Dec 5 with three ingestion watchpoints,
implemented here as LOCKED, pre-registered, deterministic rules:

1. **Schema hygiene** — DDL/sample rows come from
   `sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name`
   (no `sqlite_sequence` leakage). Prompt length is measured across all DBs;
   `est_tokens = ceil(chars / 3)` is a CONSERVATIVE proxy (transformers is
   absent from the local venv — exact token counts get logged by the
   canary/probe images, which carry transformers). If the max exceeds 3072,
   a deterministic cell-width cap is auto-selected (largest of
   [256,192,128,96,64,48,32,24,16] that brings the max under 3072) and applied
   IDENTICALLY for base and fine-tune (it lives in the contract renderer).
2. **Deterministic gold audit** — every gold SQL executes under the locked
   verifier; non-executable and 0-row golds are excluded ONLY by this
   pre-registered rule, with exact counts + item ids + reason codes recorded
   in the manifest. Never model-conditioned. VM-budget aborts are counted
   separately (the timeout watchpoint).
3. **Stratified probe draw** — the ~50-item probe subset is sampled
   deterministically across all 20 dev DBs (DBs sorted by name; even-index DBs
   contribute 3, odd-index 2; within a DB, `random.Random(--seed)` samples
   without replacement from items sorted by source index), so no single DB
   dominates the transfer baseline. Rule + seed + ids are recorded.

Additional audits (design §13 / audit B3): window-function scan over the gold
SQL + a `gold_is_ranking` violation check (paren-stripping must NOT mark
window/CTE-inner ORDER BY as ranking) + the tie-break audit: a gold is compared
as ORDERED only when its outer ORDER BY references a single-column PRIMARY KEY
column of the DB, detected via `PRAGMA table_info` and case-folded on BOTH
sides (SQLite identifiers are case-insensitive; [OP] audit fix #2 replaced the
DDL regexes, which mis-captured across commas and missed quoted/lowercase
forms); multi-column PKs do not qualify. Everything else with an outer ORDER BY
compares as a multiset so valid ties cannot randomly fail. Counts + the exact
ordered=True SQL list land in the manifest for the 1-to-N JOIN duplication
eyeball check.

Outputs (deterministic; no timestamps anywhere):

    <out>/dbs/<db_id>.sqlite        the dev DB bytes (sha256 in the manifest)
    <out>/items.jsonl               every valid item (suite="ood_real", probe flag)
    <out>/items_probe.jsonl         the stratified probe subset (suite="probe")
    <out>/MANIFEST.json             provenance + audits + rule text + sha256s

Chain of custody: `--zip-sha-published` (the pin from the source repo's card)
must equal `--zip-sha-verified` (recomputed locally after download); the script
refuses to run on a mismatch (exit 5).

Usage:
    python ingest_ood_real.py --source-dir <extracted> --out <dir> \
        --repo-id HAL-9001/spider-databases --repo-sha <git sha> \
        --zip-sha-published <pin> --zip-sha-verified <recomputed> [--seed 20261205]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

from generate_data import render_val
from sql_verifier import (
    _strip_parens_and_literals,
    execute_readonly,
    gold_is_ranking,
)

SAMPLE_N = 2  # ood_real uses 2 sample rows per table (design §5.1)
EST_TOKENS_DIVISOR = 3  # conservative char->token proxy (see module docstring)
PROMPT_TOKEN_BUDGET = 3072  # [OP] watchpoint 1 threshold
CAP_CANDIDATES = [256, 192, 128, 96, 64, 48, 32, 24, 16]
PROBE_SEED_DEFAULT = 20261205

DIALECT_LINE = (
    "Target dialect: SQLite 3. Write exactly one read-only SQL query as your "
    "answer, inside exactly one ```sql fenced block."
)

_WINDOW_RE = re.compile(
    r"\bOVER\s*\(|\bROW_NUMBER\b|\bRANK\s*\(|\bDENSE_RANK\b|\bNTILE\b|\bLAG\s*\(|"
    r"\bLEAD\s*\(|\bFIRST_VALUE\b|\bLAST_VALUE\b|\bPERCENT_RANK\b|\bCUME_DIST\b",
    re.IGNORECASE,
)
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\bLIMIT\b", re.IGNORECASE)
_ORDER_KEYS_RE = re.compile(r"ORDER\s+BY\s+(.*?)(?:\bLIMIT\b|$)", re.IGNORECASE | re.DOTALL)
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
# [OP] audit fix #2: the DDL-regex PK parsers are GONE (they mis-captured
# across commas and missed quoted/lowercase forms). Single-column PKs now come
# from PRAGMA table_info in unique_pk_names() below.

EXCLUSION_RULE_TEXT = (
    "Pre-registered deterministic exclusion rule ([OP] watchpoint 2, Dec 5): an item "
    "is excluded from the ood_real suite iff its gold SQL does not execute under the "
    "locked verifier (any failure reason) OR its gold result set is empty. Counts, "
    "item ids and reason codes are recorded in this manifest. The rule is model-"
    "agnostic and never conditioned on any model's output."
)
ORDERING_RULE_TEXT = (
    "Pre-registered ordering rule (design §4.1 + tie-break audit; [OP] fix #2 wording): "
    "a gold is compared as an ORDERED list only when its OUTER-level ORDER BY references "
    "a single-column PRIMARY KEY column of the DB, detected via PRAGMA table_info and "
    "case-folded on both sides (multi-column PKs do not qualify). All other valid items "
    "compare as multisets so valid ties cannot randomly fail. Window-function / CTE-inner "
    "ORDER BY never marks a gold as ranking (literal-aware paren-stripping, golden 12l-12o)."
)
PROBE_RULE_TEXT = (
    "Pre-registered stratified probe draw ([OP] watchpoint 3): dev DBs sorted by name; "
    "even-index DBs contribute 3 probe items, odd-index DBs 2 (target 50 over 20 DBs); "
    "within a DB, random.Random(seed).sample draws without replacement from items "
    "sorted by source index. Shortfalls are logged. Rule + seed + ids recorded here."
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def find_source_file(source: Path, relative: str) -> Path:
    """Locate a source file tolerating zip layout variance; returns the first hit."""
    candidates = [
        source / relative,
        source / "spider_data" / relative,
        source / "spider_data" / "data" / relative,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    hits = sorted(source.rglob(Path(relative).name))
    if hits:
        return hits[0]
    raise SystemExit(f"source layout: could not locate {relative} under {source}")


def find_db_path(source: Path, db_id: str) -> Path:
    direct = source / "database" / db_id / f"{db_id}.sqlite"
    if direct.exists():
        return direct
    nested = source / "spider_data" / "database" / db_id / f"{db_id}.sqlite"
    if nested.exists():
        return nested
    hits = sorted(source.rglob(f"{db_id}.sqlite"))
    if hits:
        return hits[0]
    raise SystemExit(f"source layout: could not locate database file for db_id={db_id!r}")


def db_schema(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    """[OP] watchpoint 1 hygiene filter — no sqlite_% internals, deterministic order."""
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [(name, sql) for name, sql in rows if sql]


def sample_rows_for(conn: sqlite3.Connection, table: str, n: int) -> list[tuple[Any, ...]]:
    try:
        return conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid LIMIT {n}').fetchall()
    except sqlite3.OperationalError:
        # WITHOUT ROWID tables have no rowid; natural order is the deterministic fallback.
        return conn.execute(f'SELECT * FROM "{table}" LIMIT {n}').fetchall()


def unique_pk_names(conn: sqlite3.Connection, tables: list[str]) -> set[str]:
    """Case-folded single-column PK column names via PRAGMA table_info.

    [OP] audit fix #2: a table qualifies when EXACTLY ONE column has pk > 0
    (multi-column PKs are not a single-column total order and are excluded).
    Names are lowercased; callers compare lowercased ORDER BY keys (SQLite
    identifiers are case-insensitive)."""
    names: set[str] = set()
    for table in tables:
        rows = conn.execute(f'PRAGMA table_info("{table}")').fetchall()
        pk_cols = [r[1] for r in rows if r[5] > 0]  # r[1] = column name, r[5] = pk position
        if len(pk_cols) == 1:
            names.add(pk_cols[0].lower())
    return names


def order_by_keys(sql: str) -> list[str]:
    """Identifier tokens in the OUTER ORDER BY clause (paren/literal-stripped)."""
    stripped = _strip_parens_and_literals(sql)
    keys: list[str] = []
    for match in _ORDER_KEYS_RE.finditer(stripped):
        clause = match.group(1)
        for token in _IDENT_RE.findall(clause):
            if token.upper() in {"ASC", "DESC", "NULLS", "FIRST", "LAST"}:
                continue
            keys.append(token)
    return keys


def render_prompt(ddls: list[str], sample_block: str, question: str) -> str:
    lines = [DIALECT_LINE, "", "Database schema:"]
    lines.extend(ddl + ";" for ddl in ddls)
    lines.append("")
    lines.append(
        f"Sample rows (first {SAMPLE_N} rows of each table, in rowid order; "
        "NULL means SQL NULL):"
    )
    lines.append(sample_block)
    lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


def render_sample_block(
    tables: list[tuple[str, list[str], list[tuple[Any, ...]]]],
    cell_cap: int,
) -> str:
    blocks = []
    for table, cols, rows in tables:
        rendered_rows = []
        for row in rows:
            cells = []
            for col, value in zip(cols, row):
                if cell_cap and isinstance(value, str) and len(value) > cell_cap:
                    value = value[: cell_cap - 1] + "\u2026"
                cells.append(f"{col}={render_val(value)}")
            rendered_rows.append("(" + ", ".join(cells) + ")")
        blocks.append(f"{table}: " + "; ".join(rendered_rows))
    return "\n".join(blocks)


def collect_db_facts(source: Path, db_id: str, cell_cap: int) -> dict:
    db_path = find_db_path(source, db_id)
    db_bytes = db_path.read_bytes()
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        schema = db_schema(conn)
        tables = []
        for name, _ddl in schema:
            col_rows = conn.execute(f'SELECT * FROM "{name}" LIMIT 0').description
            cols = [c[0] for c in col_rows]
            rows = sample_rows_for(conn, name, SAMPLE_N)
            tables.append((name, cols, rows))
        ddls = [ddl for _name, ddl in schema]
        unique_pks = unique_pk_names(conn, [name for name, _ddl in schema])
    finally:
        conn.close()
    return {
        "db_id": db_id,
        "db_bytes": db_bytes,
        "db_sha256": sha256_bytes(db_bytes),
        "db_path": db_path,
        "ddls": ddls,
        "tables": tables,
        "unique_pks": unique_pks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source-dir", type=Path, required=True, help="extracted spider_data root")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--repo-sha", required=True)
    ap.add_argument("--zip-sha-published", required=True)
    ap.add_argument("--zip-sha-verified", required=True)
    ap.add_argument("--seed", type=int, default=PROBE_SEED_DEFAULT)
    ap.add_argument("--probe-count", type=int, default=50)
    args = ap.parse_args(argv)

    if args.zip_sha_published.lower() != args.zip_sha_verified.lower():
        print(
            f"REFUSING: zip sha256 mismatch — published {args.zip_sha_published} "
            f"!= verified {args.zip_sha_verified}",
            file=sys.stderr,
        )
        return 5

    dev_path = find_source_file(args.source_dir, "dev.json")
    dev_items = json.loads(dev_path.read_text(encoding="utf-8"))
    db_ids = sorted({item["db_id"] for item in dev_items})
    print(f"dev.json: {len(dev_items)} items across {len(db_ids)} DBs (source: {dev_path})")

    # --- Per-DB facts (schema hygiene filter inside collect_db_facts) -----------
    facts: dict[str, dict] = {}
    for db_id in db_ids:
        facts[db_id] = collect_db_facts(args.source_dir, db_id, cell_cap=0)

    # --- Prompt length measurement + deterministic cell-cap selection ----------
    def prompt_stats(cap: int) -> tuple[list[dict], int, int]:
        prompts = []
        max_chars = 0
        for index, item in enumerate(dev_items):
            fact = facts[item["db_id"]]
            block = render_sample_block(fact["tables"], cap)
            prompt = render_prompt(fact["ddls"], block, item["question"])
            prompts.append(prompt)
            max_chars = max(max_chars, len(prompt))
        return prompts, max_chars, math.ceil(max_chars / EST_TOKENS_DIVISOR)

    prompts, max_chars, max_est = prompt_stats(0)
    cell_cap = 0
    cap_search: list[dict] = []
    if max_est > PROMPT_TOKEN_BUDGET:
        for cap in CAP_CANDIDATES:
            _p, cap_chars, cap_est = prompt_stats(cap)
            cap_search.append({"cell_cap": cap, "max_chars": cap_chars, "max_est_tokens": cap_est})
            if cap_est <= PROMPT_TOKEN_BUDGET:
                cell_cap = cap
                prompts, max_chars, max_est = prompt_stats(cap)
                break
        if cell_cap == 0:
            print("CAP REQUIRED but no candidate fits under the budget:", cap_search, file=sys.stderr)
            return 4
    wide_cells = sorted(
        (
            (len(v), table, col)
            for table, _cols, rows in (t for f in facts.values() for t in f["tables"])
            for row in rows
            for col, v in zip(_cols, row)
            if isinstance(v, str)
        ),
        reverse=True,
    )[:5]

    # --- Gold audit + tie-break/window audits ([OP] watchpoint 2) ---------------
    valid: list[dict] = []
    excluded_nonexecutable: list[dict] = []
    excluded_zero_row: list[dict] = []
    vm_budget_aborts: list[str] = []
    window_items: list[str] = []
    ranking_violations: list[str] = []
    raw_orderby_not_outer: list[str] = []
    outer_ordered_count = 0
    order_by_limit_count = 0
    untiebroken_order_by_limit = 0
    ordered_true_count = 0
    ordered_true_items: list[dict] = []

    for index, item in enumerate(dev_items):
        fact = facts[item["db_id"]]
        gold_sql = item["query"]
        item_id = f"oodreal-{item['db_id']}-{index:04d}"
        verdict = execute_readonly(fact["db_bytes"], gold_sql)
        if not verdict.passed:
            if verdict.reason == "vm-budget-exceeded":
                vm_budget_aborts.append(item_id)
            excluded_nonexecutable.append({"item_id": item_id, "reason": verdict.reason})
            continue
        if not verdict.rows:
            excluded_zero_row.append({"item_id": item_id, "reason": "zero-row-gold"})
            continue
        has_window = bool(_WINDOW_RE.search(gold_sql))
        if has_window:
            window_items.append(item_id)
        outer = gold_is_ranking(gold_sql)
        if outer:
            outer_ordered_count += 1
        raw_order = bool(_ORDER_BY_RE.search(gold_sql))
        if raw_order and not outer:
            raw_orderby_not_outer.append(item_id)
        if outer and has_window:
            ranking_violations.append(item_id)
        has_limit = bool(_LIMIT_RE.search(gold_sql))
        if raw_order and has_limit:
            order_by_limit_count += 1
        # Case-insensitive on both sides ([OP] audit fix #2: gold SQL often
        # lowercases the quoted DDL identifiers).
        total_order = outer and any(
            key.lower() in fact["unique_pks"] for key in order_by_keys(gold_sql)
        )
        if raw_order and has_limit and not total_order:
            untiebroken_order_by_limit += 1
        if total_order:
            ordered_true_count += 1
            ordered_true_items.append({"item_id": item_id, "gold_sql": gold_sql})
        valid.append(
            {
                "item_id": item_id,
                "suite": "ood_real",
                "probe": False,
                "db_id": item["db_id"],
                "source_index": index,
                "question": item["question"],
                "prompt": prompts[index],
                "prompt_chars": len(prompts[index]),
                "gold_sql": gold_sql,
                "gold_rows": [list(r) for r in verdict.rows],
                "ordered": total_order,
                "db_file": f"dbs/{item['db_id']}.sqlite",
                "db_sha256": fact["db_sha256"],
                "has_window_function": has_window,
            }
        )

    # --- Stratified probe draw ([OP] watchpoint 3) ------------------------------
    per_db: dict[str, list[dict]] = {}
    for entry in valid:
        per_db.setdefault(entry["db_id"], []).append(entry)
    for entries in per_db.values():
        entries.sort(key=lambda e: e["source_index"])
    rng = random.Random(args.seed)
    probe_ids: set[str] = set()
    probe_shortfalls: list[dict] = []
    for i, db_id in enumerate(sorted(per_db)):
        target = 3 if i % 2 == 0 else 2
        pool = per_db[db_id]
        k = min(target, len(pool))
        if k < target:
            probe_shortfalls.append({"db_id": db_id, "target": target, "drawn": k})
        for entry in rng.sample(pool, k):
            entry["probe"] = True
            probe_ids.add(entry["item_id"])
    probe_count = len(probe_ids)

    # --- Write outputs ----------------------------------------------------------
    out = args.out
    (out / "dbs").mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for db_id in db_ids:
        dest = out / "dbs" / f"{db_id}.sqlite"
        shutil.copyfile(facts[db_id]["db_path"], dest)
        files[f"dbs/{db_id}.sqlite"] = sha256_file(dest)
    items_path = out / "items.jsonl"
    with items_path.open("w", encoding="utf-8", newline="\n") as fh:
        for entry in valid:
            fh.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
    probe_path = out / "items_probe.jsonl"
    with probe_path.open("w", encoding="utf-8", newline="\n") as fh:
        for entry in valid:
            if entry["probe"]:
                probe_entry = {k: v for k, v in entry.items() if k != "probe"}
                probe_entry["suite"] = "probe"
                fh.write(json.dumps(probe_entry, sort_keys=True, ensure_ascii=False) + "\n")
    files["items.jsonl"] = sha256_file(items_path)
    files["items_probe.jsonl"] = sha256_file(probe_path)

    manifest = {
        "suite": "ood_real",
        "source": {
            "repo_id": args.repo_id,
            "repo_sha": args.repo_sha,
            "zip_sha256_published": args.zip_sha_published,
            "zip_sha256_verified": args.zip_sha_verified,
            "zip_sha_match": True,
            "license": "CC-BY-SA-4.0",
            "dev_json_path": str(dev_path.relative_to(args.source_dir)),
            "provenance": "re-host of the canonical Yale Spider distribution; eval-only, never trained on",
        },
        "counts": {
            "dev_items": len(dev_items),
            "valid": len(valid),
            "excluded_nonexecutable": len(excluded_nonexecutable),
            "excluded_zero_row": len(excluded_zero_row),
            "probe_drawn": probe_count,
            "dbs": len(db_ids),
        },
        "exclusion_rule": EXCLUSION_RULE_TEXT,
        "excluded_nonexecutable_ids": excluded_nonexecutable,
        "excluded_zero_row_ids": excluded_zero_row,
        "vm_budget_aborts": vm_budget_aborts,
        "ordering_rule": ORDERING_RULE_TEXT,
        "tiebreak_audit": {
            "outer_ordered_count": outer_ordered_count,
            "raw_orderby_not_outer_count": len(raw_orderby_not_outer),
            "raw_orderby_not_outer_ids_sample": raw_orderby_not_outer[:20],
            "order_by_limit_count": order_by_limit_count,
            "untiebroken_order_by_limit_count": untiebroken_order_by_limit,
            "final_ordered_true_count": ordered_true_count,
            "dbs_with_pk_names_detected": sum(1 for f in facts.values() if f["unique_pks"]),
            # [OP] audit fix #2: the exact ordered=True SQL list, for the 1-to-N
            # JOIN duplication eyeball check.
            "ordered_true_items": ordered_true_items,
        },
        "window_audit": {
            "window_items_count": len(window_items),
            "window_items_ids_sample": window_items[:20],
            "gold_is_ranking_violations": ranking_violations,
        },
        "prompt_stats": {
            "est_tokens_rule": "ceil(chars/3) — conservative proxy (transformers absent locally); exact counts logged by canary/probe images",
            "cell_cap": cell_cap,
            "cap_candidates_tried": cap_search,
            "max_prompt_chars": max_chars,
            "max_prompt_est_tokens": max_est,
            "token_budget": PROMPT_TOKEN_BUDGET,
            "wide_cells_top5_len_table_col": wide_cells,
        },
        "probe_rule": PROBE_RULE_TEXT,
        "probe": {"seed": args.seed, "count": probe_count, "shortfalls": probe_shortfalls, "ids": sorted(probe_ids)},
        "files": files,
    }
    manifest["dataset_sha256"] = files["items.jsonl"]
    manifest["probe_sha256"] = files["items_probe.jsonl"]
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n"
    )

    report = {k: manifest[k] for k in ("counts", "tiebreak_audit", "window_audit", "prompt_stats")}
    report["probe_count"] = probe_count
    report["probe_shortfalls"] = probe_shortfalls
    report["manifest_sha256"] = sha256_file(out / "MANIFEST.json")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
