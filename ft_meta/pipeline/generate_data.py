"""ft-meta lane: parametric SQLite task generator + prompt-contract renderer (v2).

v4 changes ([OP] decision 1, Dec 5 — design §17):

- **B4 v2 recipe** (``--b4-recipe v2``): complexity-first upgrade after b4cal
  showed v1's 2-table textbook shapes sit ABOVE the [20%,65%] ceiling —
  multi-child fan-out traps, 3-table CTE+window pipelines (DENSE_RANK+share /
  LAG delta), temporal date logic, relational division, pairwise self-joins,
  and the tie-order-fixed setops ([OP] item 5). Wording policy: join paths,
  output columns + order, tie semantics, granularity and ordering fully
  explicit; SQL syntax NEVER dictated (outcomes only).
- ``--exclude-subfamilies``: training-generation holdout enforcement ([OP]
  item 6 — ``temporal_cohort`` + ``reldiv`` stay out of B4 training data and
  back the post-freeze fresh_unseen probe; the calibration probe measures all).
- **v1 recipe output stays byte-stable**: the frozen seed-303 B1-B3 set and
  the seed-404 B4-v1 set (incl. their MANIFESTs) reproduce exactly; v1's
  known defects (setops tie order, syntax dictation, "segment" jargon) are
  fixed in v2, never retro-fitted into the frozen v1 code.

PHASE1_DESIGN.md v2.1 §5.1 (prompt contract locked) with gold computed through
the verifier's own ``execute_readonly`` (single shared code path, §4).

v2 changes ([OP] audit, Dec 5 — blockers 3+4):

- **Six schema domains** (ecommerce, clinic, university, flights, library, hr)
  instead of one e-commerce schema — schema diversity for `ood_real` transfer.
- **Explicit FK column specs** ``("FK", parent_table)`` — the v1 plural/singular
  mismatch made EVERY foreign key dangle (100%); v2 resolves parents by name and
  asserts FK integrity after every build (``fk_integrity`` guard).
- **DDL carries PRIMARY KEY and REFERENCES** (the model sees real constraints).
- **Prompt/gold alignment:** questions name the exact selected columns (no
  "first two non-id columns" ambiguity); every ORDER BY tie-break is a unique
  key (parent ``id`` or the GROUP BY column — distinct per output row) per the
  §4.1 lock; B3-style-0 no longer reverses column order.
- **Leak QA covers every B1 variant** via a direct ``SELECT id`` rowid query
  (the v1 projected-column check silently skipped unordered B1), and items with
  **empty gold results are rejected** (no vacuous-pass training items).
- **Every item is stamped with its ``suite``** (the manifest alone is not enough
  for the eval CLI's suite filter).
- B1 predicate values are drawn from the column's ACTUAL values (gold is never
  empty by construction); NAME pools enlarged to 16.

Determinism: same ``--seed`` + ``--count`` -> byte-identical ``items.jsonl``,
DB files and ``MANIFEST.json`` (no timestamps; one seeded ``random.Random(seed)``
stream seeded with a plain int).

Bands (§5.1):
  B1  single-table SELECT with filters (unordered) or ORDER BY id + LIMIT (ordered)
  B2  join + GROUP BY/HAVING + aggregates (ordered by total DESC + group col)
  B3  IN/EXISTS subqueries, non-recursive CTE, 3-table chain + CASE
      (recursive-CTE variant only behind --allow-recursive)

Answer-leak QA (§5.1): B1 items whose gold rowids all sit inside the sampled
prefix (rowid <= SAMPLE_N) are dropped (regeneration attempts consumed by the
caller loop).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from sql_verifier import VM_BUDGET_INVOCATIONS, execute_readonly, gold_is_ranking, verify_item

SAMPLE_N = 3  # sample rows per table (generated schemas; ood_real uses 2)

BASE_DATE = date(2025, 1, 1)  # ISO dates: '2025-03-14' format visible in sample rows

PERSON_NAMES = [
    "Ana Ruiz", "Bo Chen", "Cy Okoro", "Di Martinez", "Eli Johnson", "Farid Aziz",
    "Gia Kim", "Hugo Silva", "Ivy Novak", "Jon Price", "Kim Yee", "Luca Bianchi",
    "Mia Torres", "Nils Berg", "Omar Haddad", "Priya Nair",
]

# Column source kinds: a plain string = domain pool key; a tuple = built-in:
#   ("FK", parent_table) | ("DATE",) | ("AMOUNT",) | ("INT", lo, hi)
# Every table's first column is the implicit "id INTEGER PRIMARY KEY".

DOMAINS: dict[str, dict[str, Any]] = {
    "ecommerce": {
        "pools": {
            "PERSON": PERSON_NAMES,
            "PRODUCT": ["cordless drill", "camp tent", "kettle", "router", "monitor arm", "desk lamp", "water filter", "tool set"],
            "CITY": ["DFW", "IAD", "SEA", "ORD", "ATX", "MCO", "DEN"],
            "COUNTRY": ["US", "CA", "MX", None],
            "STATUS": ["SHIPPED", "PENDING", "CANCELLED", "REFUNDED"],
            "CATEGORY": ["tools", "outdoor", "kitchen", "electronics", "home", "sports"],
            "METHOD": ["card", "paypal", "wire", "cash"],
            "CARRIER": ["ups", "fedex", "dhl", "usps"],
            "NOTE": [None, "a;b", "fragile", "gift", ""],
            "BODY": [None, "great", "ok", ""],
        },
        "enum_keys": {"STATUS", "CATEGORY", "METHOD", "CARRIER"},
        "tables": [
            ("customers", [("name", "TEXT", False, "PERSON"), ("city", "TEXT", False, "CITY"), ("country", "TEXT", True, "COUNTRY"), ("signup_date", "TEXT", False, ("DATE",))]),
            ("orders", [("customer_id", "INTEGER", False, ("FK", "customers")), ("status", "TEXT", False, "STATUS"), ("amount", "REAL", False, ("AMOUNT",)), ("note", "TEXT", True, "NOTE")]),
            ("products", [("name", "TEXT", False, "PRODUCT"), ("category", "TEXT", False, "CATEGORY"), ("price", "REAL", False, ("AMOUNT",)), ("stock", "INTEGER", False, ("INT", 0, 500))]),
            ("order_items", [("order_id", "INTEGER", False, ("FK", "orders")), ("product_id", "INTEGER", False, ("FK", "products")), ("quantity", "INTEGER", False, ("INT", 1, 5)), ("unit_price", "REAL", False, ("AMOUNT",))]),
            ("reviews", [("product_id", "INTEGER", False, ("FK", "products")), ("customer_id", "INTEGER", False, ("FK", "customers")), ("rating", "INTEGER", False, ("INT", 1, 5)), ("body", "TEXT", True, "BODY")]),
            ("warehouses", [("city", "TEXT", False, "CITY"), ("capacity", "INTEGER", False, ("INT", 0, 500))]),
            ("shipments", [("order_id", "INTEGER", False, ("FK", "orders")), ("warehouse_id", "INTEGER", False, ("FK", "warehouses")), ("shipped_date", "TEXT", False, ("DATE",)), ("carrier", "TEXT", False, "CARRIER")]),
            ("payments", [("order_id", "INTEGER", False, ("FK", "orders")), ("method", "TEXT", False, "METHOD"), ("amount", "REAL", False, ("AMOUNT",)), ("paid_date", "TEXT", False, ("DATE",))]),
        ],
    },
    "clinic": {
        "pools": {
            "PERSON": PERSON_NAMES,
            "CITY": ["DFW", "IAD", "SEA", "ORD", "ATX", "MCO", "DEN"],
            "INSURANCE": ["AETNA", "BLUE_CROSS", "MEDICARE", None],
            "SPECIALTY": ["cardiology", "dermatology", "pediatrics", "radiology", "neurology"],
            "STATUS": ["COMPLETED", "CANCELLED", "NO_SHOW", "RESCHEDULED"],
            "MEDICATION": ["amoxicillin", "metformin", "atorvastatin", "lisinopril", "sertraline"],
            "RESULT": ["NORMAL", "ABNORMAL", "PENDING"],
        },
        "enum_keys": {"SPECIALTY", "STATUS", "RESULT", "INSURANCE"},
        "tables": [
            ("patients", [("name", "TEXT", False, "PERSON"), ("city", "TEXT", False, "CITY"), ("insurance", "TEXT", True, "INSURANCE"), ("birthdate", "TEXT", False, ("DATE",))]),
            ("providers", [("name", "TEXT", False, "PERSON"), ("specialty", "TEXT", False, "SPECIALTY")]),
            ("appointments", [("patient_id", "INTEGER", False, ("FK", "patients")), ("provider_id", "INTEGER", False, ("FK", "providers")), ("status", "TEXT", False, "STATUS"), ("appt_date", "TEXT", False, ("DATE",)), ("fee", "REAL", False, ("AMOUNT",))]),
            ("prescriptions", [("appointment_id", "INTEGER", False, ("FK", "appointments")), ("patient_id", "INTEGER", False, ("FK", "patients")), ("medication", "TEXT", False, "MEDICATION"), ("refills", "INTEGER", False, ("INT", 0, 11)), ("cost", "REAL", False, ("AMOUNT",))]),
            ("labs", [("appointment_id", "INTEGER", False, ("FK", "appointments")), ("result", "TEXT", False, "RESULT")]),
        ],
    },
    "university": {
        "pools": {
            "PERSON": PERSON_NAMES,
            "DEPT": ["cs", "math", "physics", "history", "biology", "art"],
            "COURSE": ["CS101", "MATH204", "PHYS110", "HIST150", "BIO101", "ART220", "CS245", "MATH310"],
            "STATUS": ["ENROLLED", "WITHDRAWN", "COMPLETED", "AUDITING"],
            "GRADE": ["A", "B", "C", "D", "F", None],
        },
        "enum_keys": {"DEPT", "COURSE", "STATUS", "GRADE"},
        "tables": [
            ("departments", [("name", "TEXT", False, "DEPT"), ("budget", "REAL", False, ("AMOUNT",))]),
            ("instructors", [("name", "TEXT", False, "PERSON"), ("dept_id", "INTEGER", False, ("FK", "departments")), ("salary", "REAL", False, ("AMOUNT",))]),
            ("courses", [("code", "TEXT", False, "COURSE"), ("dept_id", "INTEGER", False, ("FK", "departments"))]),
            ("students", [("name", "TEXT", False, "PERSON"), ("major", "TEXT", False, "DEPT"), ("enroll_year", "INTEGER", False, ("INT", 2018, 2025))]),
            ("enrollments", [("student_id", "INTEGER", False, ("FK", "students")), ("course_id", "INTEGER", False, ("FK", "courses")), ("status", "TEXT", False, "STATUS"), ("grade", "TEXT", True, "GRADE"), ("fee", "REAL", False, ("AMOUNT",))]),
        ],
    },
    "flights": {
        "pools": {
            "PERSON": PERSON_NAMES,
            "AIRPORT": ["DFW", "IAD", "SEA", "ORD", "ATX", "MCO", "DEN", "LAX"],
            "CITY": ["DFW", "IAD", "SEA", "ORD", "ATX", "MCO", "DEN"],
            "COUNTRY": ["US", "CA", "MX", None],
            "STATUS": ["ON_TIME", "DELAYED", "CANCELLED", "DIVERTED"],
            "TIER": ["BLUE", "GOLD", "PLATINUM"],
            "BSTATUS": ["CONFIRMED", "CANCELLED", "WAITLIST"],
            "CARRIER": ["ups", "fedex", "dhl", "usps"],
        },
        "enum_keys": {"AIRPORT", "STATUS", "TIER", "BSTATUS"},
        "tables": [
            ("airports", [("code", "TEXT", False, "AIRPORT"), ("city", "TEXT", False, "CITY"), ("country", "TEXT", True, "COUNTRY")]),
            ("flights", [("origin_id", "INTEGER", False, ("FK", "airports")), ("destination_id", "INTEGER", False, ("FK", "airports")), ("status", "TEXT", False, "STATUS"), ("fare", "REAL", False, ("AMOUNT",)), ("depart_date", "TEXT", False, ("DATE",))]),
            ("passengers", [("name", "TEXT", False, "PERSON"), ("city", "TEXT", False, "CITY"), ("tier", "TEXT", False, "TIER")]),
            ("bookings", [("flight_id", "INTEGER", False, ("FK", "flights")), ("passenger_id", "INTEGER", False, ("FK", "passengers")), ("bstatus", "TEXT", False, "BSTATUS"), ("fare_paid", "REAL", False, ("AMOUNT",)), ("booked_date", "TEXT", False, ("DATE",))]),
        ],
    },
    "library": {
        "pools": {
            "PERSON": PERSON_NAMES,
            "TITLE": ["Introduction to Databases", "Clean Code Revisited", "The Lost Cartography", "Systems Without Tears", "A Field Guide to Graphs", "Compilers in Practice", "Data at Scale", "Networks Explained"],
            "CATEGORY": ["fiction", "reference", "children", "periodicals", "media"],
            "CITY": ["DFW", "IAD", "SEA", "ORD", "ATX", "MCO", "DEN"],
            "COUNTRY": ["US", "CA", "MX", None],
            "STATUS": ["BORROWED", "RETURNED", "OVERDUE", "LOST"],
        },
        "enum_keys": {"TITLE", "CATEGORY", "STATUS"},
        "tables": [
            ("authors", [("name", "TEXT", False, "PERSON"), ("country", "TEXT", True, "COUNTRY")]),
            ("books", [("author_id", "INTEGER", False, ("FK", "authors")), ("title", "TEXT", False, "TITLE"), ("category", "TEXT", False, "CATEGORY"), ("published_year", "INTEGER", False, ("INT", 1990, 2024))]),
            ("members", [("name", "TEXT", False, "PERSON"), ("city", "TEXT", False, "CITY"), ("joined_date", "TEXT", False, ("DATE",))]),
            ("loans", [("member_id", "INTEGER", False, ("FK", "members")), ("book_id", "INTEGER", False, ("FK", "books")), ("status", "TEXT", False, "STATUS"), ("loan_date", "TEXT", False, ("DATE",)), ("due_date", "TEXT", False, ("DATE",)), ("fine", "REAL", False, ("AMOUNT",))]),
        ],
    },
    "hr": {
        "pools": {
            "PERSON": PERSON_NAMES,
            "DEPT": ["engineering", "sales", "support", "finance", "legal", "ops"],
            "BUILDING": ["A1", "B2", "C3", "D4"],
            "STATUS": ["ACTIVE", "ON_LEAVE", "TERMINATED", "REMOTE"],
            "PROJ": ["atlas", "borealis", "cascade", "dorado", "everest"],
            "ROLE": ["lead", "dev", "qa", "analyst"],
        },
        "enum_keys": {"DEPT", "BUILDING", "STATUS", "PROJ", "ROLE"},
        "tables": [
            ("departments", [("name", "TEXT", False, "DEPT"), ("building", "TEXT", False, "BUILDING")]),
            ("employees", [("name", "TEXT", False, "PERSON"), ("dept_id", "INTEGER", False, ("FK", "departments")), ("status", "TEXT", False, "STATUS"), ("salary", "REAL", False, ("AMOUNT",)), ("hire_date", "TEXT", False, ("DATE",))]),
            ("projects", [("name", "TEXT", False, "PROJ"), ("dept_id", "INTEGER", False, ("FK", "departments")), ("budget", "REAL", False, ("AMOUNT",))]),
            ("assignments", [("employee_id", "INTEGER", False, ("FK", "employees")), ("project_id", "INTEGER", False, ("FK", "projects")), ("role", "TEXT", False, "ROLE"), ("hours", "INTEGER", False, ("INT", 1, 40)), ("rate", "REAL", False, ("AMOUNT",))]),
            ("performance", [("employee_id", "INTEGER", False, ("FK", "employees")), ("year", "INTEGER", False, ("INT", 2022, 2025)), ("score", "INTEGER", False, ("INT", 1, 10))]),
        ],
    },
}


@dataclass
class TableSpec:
    name: str
    cols: list[tuple[str, str, bool, Any]]  # (col, type, nullable, src) INCLUDING id
    ddl: str
    rows: list[tuple[Any, ...]]
    fk_map: dict[str, str]  # col -> parent table

    def col_names(self) -> list[str]:
        return [c for c, _t, _n, _s in self.cols]

    def text_pool_cols(self) -> list[str]:
        return [c for c, t, _n, s in self.cols[1:] if t == "TEXT" and isinstance(s, str)]

    def enum_cols(self, domain: dict) -> list[str]:
        return [c for c in self.text_pool_cols() if self._src_of(c) in domain["enum_keys"]]

    def _src_of(self, col: str) -> Any:
        for c, _t, _n, s in self.cols:
            if c == col:
                return s
        raise KeyError(col)

    def amount_col(self) -> str | None:
        for c, t, _n, _s in self.cols:
            if t == "REAL":
                return c
        return None


@dataclass
class SchemaSpec:
    domain: str
    tables: list[TableSpec]
    ddls: list[str]


def _draw(rng: random.Random, src: Any, pools: dict, fk_ids: dict[str, list[int]]) -> Any:
    if isinstance(src, tuple):
        kind = src[0]
        if kind == "FK":
            return rng.choice(fk_ids[src[1]])
        if kind == "DATE":
            return (BASE_DATE + timedelta(days=rng.randint(0, 700))).isoformat()
        if kind == "AMOUNT":
            return round(rng.uniform(1.0, 500.0), 2)
        if kind == "INT":
            return rng.randint(src[1], src[2])
        raise AssertionError(f"unknown column source {src!r}")
    return rng.choice(pools[src])


def build_schema(rng: random.Random, *, small: bool, rows: tuple[int, int] | None = None) -> SchemaSpec:
    domain_name = rng.choice(sorted(DOMAINS))
    domain = DOMAINS[domain_name]
    n_tables = rng.randint(4, len(domain["tables"]))
    chosen = domain["tables"][:n_tables]  # topological order -> every prefix is FK-closed
    pools = domain["pools"]
    tables: list[TableSpec] = []
    rows_by_table: dict[str, list[tuple[Any, ...]]] = {}
    fk_ids: dict[str, list[int]] = {}
    for tname, cols in chosen:
        fk_map = {c: s[1] for c, _t, _n, s in cols if isinstance(s, tuple) and s[0] == "FK"}
        ddl_cols = ["id INTEGER PRIMARY KEY"]
        for c, t, nullable, s in cols:
            piece = f"{c} {t}"
            if not nullable:
                piece += " NOT NULL"
            if c in fk_map:
                piece += f" REFERENCES {fk_map[c]}(id)"
            ddl_cols.append(piece)
        ddl = f"CREATE TABLE {tname}({', '.join(ddl_cols)})"
        spec = TableSpec(name=tname, cols=[("id", "INTEGER", False, None)] + list(cols), ddl=ddl, rows=[], fk_map=fk_map)
        row_lo, row_hi = rows if rows else ((8, 20) if small else (40, 160))
        n_rows = rng.randint(row_lo, row_hi)
        # Local name is tbl_rows: `rows` is the row-range PARAMETER — shadowing it
        # here crashed the second table's unpack (caught at the $0 gate, not in a job).
        tbl_rows: list[tuple[Any, ...]] = []
        for i in range(1, n_rows + 1):
            row: list[Any] = [i]
            for c, _t, _n, s in cols:
                row.append(_draw(rng, s, pools, fk_ids))
            tbl_rows.append(tuple(row))
        spec.rows = tbl_rows
        tables.append(spec)
        rows_by_table[tname] = tbl_rows
        fk_ids[tname] = [r[0] for r in tbl_rows]
    # FK integrity guard ([OP] audit blocker 3): every FK value resolves.
    for t in tables:
        for col, parent in t.fk_map.items():
            idx = t.col_names().index(col)
            parent_ids = set(rows_by_table[parent][i][0] for i in range(len(rows_by_table[parent])))
            bad = [r[idx] for r in t.rows if r[idx] not in parent_ids]
            if bad:
                raise RuntimeError(f"FK integrity violation: {t.name}.{col} -> {parent}: {bad[:5]}")
    return SchemaSpec(domain=domain_name, tables=tables, ddls=[t.ddl for t in tables])


def build_db_bytes(schema: SchemaSpec) -> bytes:
    conn = sqlite3.connect(":memory:")
    for ddl in schema.ddls:
        conn.execute(ddl)
    for t in schema.tables:
        placeholders = ", ".join("?" for _ in t.cols)
        conn.executemany(f"INSERT INTO {t.name} VALUES ({placeholders})", t.rows)
    conn.commit()
    data = conn.serialize()
    conn.close()
    return data


def render_val(v: Any) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    return repr(v)


def sample_rows(t: TableSpec, n: int = SAMPLE_N) -> list[tuple[Any, ...]]:
    return t.rows[:n]  # insertion order == rowid order (INTEGER PRIMARY KEY)


def render_prompt(schema: SchemaSpec, question: str, n: int = SAMPLE_N, evidence: str | None = None) -> str:
    # evidence=None (default) -> byte-identical to the pre-B5 output (frozen
    # recipes never pass it). With evidence, the block matches the BIRD probe
    # contract exactly (ingest_bird.render_item_prompt): "", "External
    # knowledge: ...", "" before the Question.
    lines = [
        "Target dialect: SQLite 3. Write exactly one read-only SQL query as your answer, inside exactly one ```sql fenced block.",
        "",
        "Database schema:",
    ]
    lines.extend(t.ddl + ";" for t in schema.tables)
    lines.append("")
    lines.append(f"Sample rows (first {n} rows of each table, in rowid order; NULL means SQL NULL):")
    for t in schema.tables:
        rendered = "; ".join(
            "(" + ", ".join(f"{c}={render_val(v)}" for c, v in zip(t.col_names(), row)) + ")"
            for row in sample_rows(t, n)
        )
        lines.append(f"{t.name}: {rendered}")
    if evidence is not None and str(evidence).strip():
        lines.append("")
        lines.append(f"External knowledge: {str(evidence).strip()}")
    lines.append("")
    lines.append(f"Question: {question}")
    return "\n".join(lines)


# --- Query families (generic across domains) -----------------------------------


def _literal(v: Any) -> str:
    assert isinstance(v, str) and "'" not in v, f"unquotable pool value {v!r}"
    return f"'{v}'"


def _distinct_values(t: TableSpec, col: str) -> list[Any]:
    idx = t.col_names().index(col)
    vals = {r[idx] for r in t.rows}
    return sorted(v for v in vals if isinstance(v, str) and v and "'" not in v)


def _fk_pairs(schema: SchemaSpec) -> list[tuple[TableSpec, TableSpec, str]]:
    by = {t.name: t for t in schema.tables}
    pairs = []
    for t in schema.tables:
        for col, parent in t.fk_map.items():
            pairs.append((t, by[parent], col))
    return pairs


def gen_b1(rng: random.Random, schema: SchemaSpec) -> tuple[str, str, list[TableSpec]] | None:
    candidates = [t for t in schema.tables if t.text_pool_cols()]
    if not candidates:
        return None
    t = rng.choice(candidates)
    pred_col = rng.choice(t.text_pool_cols())
    values = _distinct_values(t, pred_col)
    if not values:
        return None
    val = rng.choice(values)
    others = [c for c in t.text_pool_cols() if c != pred_col][:2]
    sel = (others + [pred_col])[:3]
    where = f"{pred_col} = {_literal(val)}"
    if rng.random() < 0.5:
        sql = f"SELECT {', '.join(sel)} FROM {t.name} WHERE {where}"
        q = f"List the {', '.join(sel)} of every {t.name} where {pred_col} equals {val}."
    else:
        n = rng.randint(3, 10)
        sql = f"SELECT {', '.join(sel)}, id FROM {t.name} WHERE {where} ORDER BY id LIMIT {n}"
        q = (
            f"List the {', '.join(sel)} and the id of every {t.name} where {pred_col} equals {val}, "
            f"ordered by id, keeping at most {n}."
        )
    # Leak-QA metadata: the exact rowid query for this predicate — no SQL parsing.
    return sql, q, [t], {"leak": f"SELECT id FROM {t.name} WHERE {where}"}


def gen_b2(rng: random.Random, schema: SchemaSpec) -> tuple[str, str, list[TableSpec]] | None:
    domain = DOMAINS[schema.domain]
    options = []
    for child, parent, fk in _fk_pairs(schema):
        amt = child.amount_col()
        if amt is None:
            continue
        group = parent.enum_cols(domain)[:1] or parent.text_pool_cols()[:1]
        if not group:
            continue
        options.append((child, parent, fk, amt, group[0]))
    if not options:
        return None
    child, parent, fk, amt, gcol = rng.choice(options)
    k = rng.randint(1, 3)
    sql = (
        f"SELECT p.{gcol}, COUNT(*) AS n_rows, SUM(c.{amt}) AS total "
        f"FROM {child.name} c JOIN {parent.name} p ON c.{fk} = p.id "
        f"GROUP BY p.{gcol} HAVING COUNT(*) >= {k} "
        f"ORDER BY total DESC, p.{gcol}"
    )
    q = (
        f"For each {parent.name} {gcol}, count the {child.name} rows and sum their {amt}, "
        f"keeping only {gcol} values with at least {k} matching rows; "
        f"order by total descending, then by {gcol}."
    )
    return sql, q, [child, parent], {}


def gen_b3(rng: random.Random, schema: SchemaSpec) -> tuple[str, str, list[TableSpec]] | None:
    domain = DOMAINS[schema.domain]
    style = rng.randint(0, 3)
    pairs = _fk_pairs(schema)
    if style == 0:  # IN subquery
        options = []
        for child, parent, fk in pairs:
            cols = [c for c in parent.text_pool_cols()]
            if cols:
                options.append((child, parent, fk, cols))
        if not options:
            return None
        child, parent, fk, cols = rng.choice(options)
        pcol = rng.choice(cols)
        values = _distinct_values(parent, pcol)
        if not values:
            return None
        val = rng.choice(values)
        sel = (child.text_pool_cols()[:2] or ["id"])
        sql = (
            f"SELECT {', '.join(sel)}, id FROM {child.name} "
            f"WHERE {fk} IN (SELECT id FROM {parent.name} WHERE {pcol} = {_literal(val)})"
        )
        q = (
            f"List the {', '.join(sel)} and the id of every {child.name} whose {parent.name} "
            f"has {pcol} equal to {val}."
        )
        return sql, q, [child, parent], {}
    if style == 1:  # EXISTS
        options = [(c, p, fk) for c, p, fk in pairs if c.amount_col()]
        if not options:
            return None
        child, parent, fk = rng.choice(options)
        amt = child.amount_col()
        assert amt
        threshold = round(rng.uniform(10.0, 100.0), 2)
        sql = (
            f"SELECT p.id FROM {parent.name} p WHERE EXISTS "
            f"(SELECT 1 FROM {child.name} c WHERE c.{fk} = p.id AND c.{amt} >= {threshold})"
        )
        q = (
            f"List the ids of every {parent.name} that has at least one {child.name} with "
            f"{amt} greater than or equal to {threshold}."
        )
        return sql, q, [child, parent], {}
    if style == 2:  # non-recursive CTE; unique tie-break on parent id (§4.1 lock)
        options = [(c, p, fk) for c, p, fk in pairs if c.amount_col()]
        if not options:
            return None
        child, parent, fk = rng.choice(options)
        amt = child.amount_col()
        assert amt
        cutoff = round(rng.uniform(50.0, 200.0), 2)
        sql = (
            f"WITH per_parent AS (SELECT {fk}, SUM({amt}) AS total FROM {child.name} GROUP BY {fk}) "
            f"SELECT p.id, pp.total FROM per_parent pp JOIN {parent.name} p ON p.id = pp.{fk} "
            f"WHERE pp.total >= {cutoff} ORDER BY pp.total DESC, p.id"
        )
        q = (
            f"For every {parent.name} whose total {child.name} {amt} is at least {cutoff}, "
            f"list the {parent.name} id and the total, ordered by total descending then id."
        )
        return sql, q, [child, parent], {}
    # 3-table chain + CASE: child -> parent -> grandparent
    by = {t.name: t for t in schema.tables}
    chains = []
    for child, parent, fk1 in pairs:
        for fk2, grand_name in parent.fk_map.items():
            grand = by.get(grand_name)
            if grand is not None and child.amount_col():
                chains.append((child, parent, fk1, grand, fk2))
    if not chains:
        return None
    child, parent, fk1, grand, fk2 = rng.choice(chains)
    amt = child.amount_col()
    assert amt
    gcols = grand.enum_cols(domain) or grand.text_pool_cols()
    if not gcols:
        return None
    gcol = gcols[0]
    cut = round(rng.uniform(10.0, 50.0), 2)
    sql = (
        f"SELECT g.{gcol}, CASE WHEN SUM(c.{amt}) >= {cut} THEN 'high' ELSE 'low' END AS band "
        f"FROM {child.name} c JOIN {parent.name} p ON c.{fk1} = p.id "
        f"JOIN {grand.name} g ON p.{fk2} = g.id "
        f"GROUP BY g.{gcol} ORDER BY g.{gcol}"
    )
    q = (
        f"For each {grand.name} {gcol}, sum the {child.name} {amt} across the join, and label the "
        f"band 'high' when the sum is at least {cut}, else 'low'; order by {gcol}."
    )
    return sql, q, [child, parent, grand], {}


B4_SUBFAMILIES = [
    "window_topn",
    "window_running",
    "antijoin",
    "nulltrap",
    "cte_agg_ratio",
    "setops_selfjoin",
]

# B4 v2 recipe ([OP] decision 1, design §17): complexity-first upgrade after the
# b4cal verdict showed v1's 2-table textbook shapes sit ABOVE the [20%,65%]
# ceiling. Wording policy (from the §16.6 audit, kept): join path, output
# columns + order, tie semantics, NULL policy, granularity and ordering are
# fully explicit; SQL SYNTAX is never dictated (no function/CTE/CAST names —
# outcomes only). New complexity classes: multi-child fan-out traps, 3-table
# composed CTE+window pipelines, temporal (date) logic, relational division,
# pairwise self-joins, and the tie-order-fixed setops.
B4_V2_SUBFAMILIES = [
    "fanout_agg",
    "cte_window_pipeline",
    "temporal_cohort",
    "reldiv",
    "pairwise_selfjoin",
    "setops_multi_fk",
]

# Weighted cycling pool for the v2 recipe: fanout_agg appears twice because
# [OP] decision-1 item 1 ranks it the highest-signal class and schema
# feasibility caps its raw yield (both child tables must sit inside the sampled
# schema prefix — ~44% of draws; an unweighted pool emitted only 4/72 fanout
# items at seed 505). Determinism: the pool is a fixed list cycled by attempt
# index, so the same seed still reproduces byte-identically.
B4_V2_POOL = [
    "fanout_agg",
    "fanout_agg",
    "cte_window_pipeline",
    "temporal_cohort",
    "reldiv",
    "pairwise_selfjoin",
    "setops_multi_fk",
]

# [OP] decision 1 item 6: holdout subfamilies are NEVER emitted into B4 training
# data (export/generation must pass --exclude-subfamilies temporal_cohort,reldiv);
# they back the post-freeze fresh_unseen probe so the headline proves SQL
# synthesis, not template memorization. The calibration probe (suite=probe)
# measures ALL subfamilies, holdout included.
B4_V2_HOLDOUT_SUBFAMILIES = ("temporal_cohort", "reldiv")


def _group_col(table: TableSpec, domain: dict) -> str | None:
    enums = table.enum_cols(domain)
    if enums:
        return enums[0]
    texts = table.text_pool_cols()
    return texts[0] if texts else None


def _pair_with_amount(
    rng: random.Random, schema: SchemaSpec, domain: dict
) -> tuple[TableSpec, TableSpec, str, str, str] | None:
    """(child, parent, fk, child_amount_col, parent_group_col) among feasible pairs."""
    options = []
    for child, parent, fk in _fk_pairs(schema):
        amt = child.amount_col()
        if amt is None:
            continue
        g = _group_col(parent, domain)
        if g is None:
            continue
        options.append((child, parent, fk, amt, g))
    return rng.choice(options) if options else None


def _nullable_text_cols(table: TableSpec) -> list[str]:
    return [
        c
        for c, t, nullable, s in table.cols
        if c != "id" and t == "TEXT" and nullable and not isinstance(s, tuple)
    ]


def gen_b4_v1(
    rng: random.Random, schema: SchemaSpec, subfamily: str
) -> tuple[str, str, list[TableSpec], dict] | None:
    """B4 v1 recipe — FROZEN ([OP] decision 1: the seed-404 calibration set stays
    byte-reproducible; its measured verdicts in results/b4cal reference it).

    Known v1 defects (fixed in v2, NOT here — see design §16.6/§17): the
    setops multi-FK gold orders by a.{g} alone (8-16 distinct values over
    100-400 rows -> plan-dependent tie order under ordered comparison), and the
    question wording dictates SQL syntax (algorithm dictation) plus the
    ambiguous "segment" jargon. Do not "fix" v1 in place: that would break the
    frozen-set reproducibility claim."""
    domain = DOMAINS[schema.domain]
    if subfamily == "window_topn":
        opt = _pair_with_amount(rng, schema, domain)
        if opt is None:
            return None
        child, parent, fk, amt, g = opt
        sql = (
            f"WITH ranked AS (SELECT p.{g} AS seg, c.id AS cid, c.{amt} AS amt, "
            f"ROW_NUMBER() OVER (PARTITION BY p.{g} ORDER BY c.{amt} DESC, c.id) AS rn "
            f"FROM {child.name} c JOIN {parent.name} p ON c.{fk} = p.id) "
            f"SELECT seg, cid, amt FROM ranked WHERE rn = 1 ORDER BY seg"
        )
        q = (
            f"Operations wants the top performer per segment. For each {parent.name} {g} segment, "
            f"find the {child.name} with the largest {amt}; when two {child.name} rows tie on {amt}, "
            f"the smaller {child.name} id wins. Using ROW_NUMBER() over the partition (ordered by "
            f"{amt} descending, then id), output the segment {g}, the winning {child.name} id, and "
            f"its {amt}, keeping only rank 1, ordered by segment."
        )
        return sql, q, [child, parent], {"subfamily": subfamily}
    if subfamily == "window_running":
        opt = _pair_with_amount(rng, schema, domain)
        if opt is None:
            return None
        child, parent, fk, amt, g = opt
        seg_values = _distinct_values(parent, g)
        if not seg_values:
            return None
        v = rng.choice(seg_values)
        sql = (
            f"SELECT c.id, SUM(c.{amt}) OVER (ORDER BY c.id) AS running_total "
            f"FROM {child.name} c JOIN {parent.name} p ON c.{fk} = p.id "
            f"WHERE p.{g} = {_literal(v)} ORDER BY c.id"
        )
        q = (
            f"For the operations review of segment {g} equal to '{v}': list every {child.name} id "
            f"in that segment together with the running total of {amt} accumulated in ascending "
            f"{child.name} id order (a window SUM ordered by id), ordered by id ascending."
        )
        return sql, q, [child, parent], {"subfamily": subfamily}
    if subfamily == "antijoin":
        opt = _pair_with_amount(rng, schema, domain)
        if opt is None:
            return None
        child, parent, fk, amt, g = opt
        ecols = child.enum_cols(domain)
        if ecols and rng.random() < 0.5:
            ecol = rng.choice(ecols)
            vals = _distinct_values(child, ecol)
            if len(vals) >= 2:
                v1, v2 = rng.sample(vals, 2)
                sql = (
                    f"SELECT p.id, p.{g} FROM {parent.name} p "
                    f"WHERE EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk} = p.id AND c.{ecol} = {_literal(v1)}) "
                    f"AND EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk} = p.id AND c.{ecol} = {_literal(v2)}) "
                    f"ORDER BY p.id"
                )
                q = (
                    f"Catalog check: list the id and {g} of every {parent.name} that has at least one "
                    f"{child.name} with {ecol} equal to '{v1}' AND at least one {child.name} with "
                    f"{ecol} equal to '{v2}' — two independent EXISTS conditions joined by AND — "
                    f"ordered by id ascending."
                )
                return sql, q, [child, parent], {"subfamily": subfamily}
        x = round(rng.uniform(50.0, 150.0), 2)
        sql = (
            f"SELECT p.id, p.{g} FROM {parent.name} p "
            f"WHERE NOT EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk} = p.id AND c.{amt} >= {x}) "
            f"ORDER BY p.id"
        )
        q = (
            f"Compliance sweep: list the id and {g} of every {parent.name} that has NO {child.name} "
            f"with {amt} greater than or equal to {x} — express it as NOT EXISTS or an equivalent "
            f"LEFT JOIN ... IS NULL anti-join — ordered by id ascending."
        )
        return sql, q, [child, parent], {"subfamily": subfamily}
    if subfamily == "nulltrap":
        options = []
        for child, parent, fk in _fk_pairs(schema):
            amt = child.amount_col()
            ncs = _nullable_text_cols(child)
            if amt is None or not ncs:
                continue
            g = _group_col(parent, domain)
            if g is None:
                continue
            options.append((child, parent, fk, amt, g, ncs))
        if not options:
            return None
        child, parent, fk, amt, g, ncs = rng.choice(options)
        ncol = rng.choice(ncs)
        sql = (
            f"SELECT p.{g}, COUNT(c.{ncol}) AS n_nonnull, "
            f"COALESCE(SUM(CASE WHEN c.{ncol} IS NOT NULL THEN c.{amt} END), 0) AS total "
            f"FROM {parent.name} p LEFT JOIN {child.name} c ON c.{fk} = p.id "
            f"GROUP BY p.{g} ORDER BY p.{g}"
        )
        q = (
            f"Data-hygiene report: for each {parent.name} {g} segment, count the {child.name} rows "
            f"whose {ncol} is NOT NULL and sum their {amt} over exactly those rows — rows whose "
            f"{ncol} IS NULL contribute nothing to either number. Include every {parent.name} "
            f"segment even when it has zero qualifying {child.name} rows (count 0 and total 0 via "
            f"COALESCE). Output the {g}, the count, and the total, ordered by {g}."
        )
        return sql, q, [child, parent], {"subfamily": subfamily}
    if subfamily == "cte_agg_ratio":
        opt = _pair_with_amount(rng, schema, domain)
        if opt is None:
            return None
        child, parent, fk, amt, g = opt
        cut = round(rng.uniform(1.0, 20.0), 2)
        sql = (
            f"WITH per_parent AS (SELECT {fk}, SUM({amt}) AS total FROM {child.name} GROUP BY {fk}), "
            f"grand AS (SELECT SUM(total) AS grand_total FROM per_parent) "
            f"SELECT p.{g}, pp.total, CAST(ROUND(pp.total / g.grand_total, 4) AS REAL) AS share "
            f"FROM per_parent pp JOIN {parent.name} p ON p.id = pp.{fk} CROSS JOIN grand g "
            f"WHERE pp.total >= {cut} ORDER BY share DESC, p.{g}, p.id"
        )
        q = (
            f"Finance wants concentration: compute each {parent.name}'s total {amt} across its "
            f"{child.name} rows, keeping only {parent.name} whose total is at least {cut}. Then "
            f"compute each kept {parent.name}'s share of the GRAND total across ALL {parent.name} "
            f"(including those below the cutoff), as the total divided by the grand total, CAST to "
            f"REAL and ROUND to 4 decimals. Output the {g}, the total, and the share, ordered by "
            f"share descending, then {g}, then {parent.name} id."
        )
        return sql, q, [child, parent], {"subfamily": subfamily}
    # setops_selfjoin: prefer a genuine multi-FK shape; else an EXCEPT band difference.
    by = {t.name: t for t in schema.tables}
    multi: list[tuple[TableSpec, TableSpec, str, str]] = []
    for t in schema.tables:
        targets: dict[str, list[str]] = {}
        for col, parent_name in t.fk_map.items():
            targets.setdefault(parent_name, []).append(col)
        for parent_name, cols in targets.items():
            if len(cols) >= 2 and parent_name in by:
                multi.append((t, by[parent_name], cols[0], cols[1]))
    if multi:
        child, parent, fk1, fk2 = rng.choice(multi)
        gcols = parent.text_pool_cols()
        if not gcols:
            return None
        g = gcols[0]
        sql = (
            f"SELECT a.{g}, "
            f"(SELECT COUNT(*) FROM {child.name} c WHERE c.{fk1} = a.id) AS first_count, "
            f"(SELECT COUNT(*) FROM {child.name} c WHERE c.{fk2} = a.id) AS second_count "
            f"FROM {parent.name} a "
            f"WHERE EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk1} = a.id) "
            f"AND EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk2} = a.id) "
            f"ORDER BY a.{g}"
        )
        q = (
            f"Network analysis: for every {parent.name} that is the target of at least one {child.name} "
            f"via {fk1} AND at least one {child.name} via {fk2}, output its {g}, the number of "
            f"{child.name} rows arriving through {fk1}, and the number arriving through {fk2} — two "
            f"correlated counts — ordered by {g}."
        )
        return sql, q, [child, parent], {"subfamily": subfamily}
    opt = _pair_with_amount(rng, schema, domain)
    if opt is None:
        return None
    child, parent, fk, amt, g = opt
    x = round(rng.uniform(20.0, 80.0), 2)
    y = round(x + rng.uniform(50.0, 150.0), 2)
    sql = (
        f"SELECT {fk} FROM {child.name} WHERE {amt} >= {x} "
        f"EXCEPT "
        f"SELECT {fk} FROM {child.name} WHERE {amt} >= {y} "
        f"ORDER BY 1"
    )
    q = (
        f"Set hygiene: using EXCEPT, list every {parent.name} id that has at least one {child.name} "
        f"with {amt} greater than or equal to {x}, EXCEPT those {parent.name} ids that also have at "
        f"least one {child.name} with {amt} greater than or equal to {y}. Order the result by the "
        f"id column ascending."
    )
    return sql, q, [child, parent], {"subfamily": subfamily}


# --- B4 v2 helpers ([OP] decision 1: complexity-first upgrade) ----------------


def _sum_col(table: TableSpec) -> str | None:
    """First REAL column, else a legitimate INTEGER measure column.

    INTEGER fallback excludes FK-sourced columns (SUM(reviews.product_id) was
    the v2 first-draft garbage metric caught at the $0 spot-check) and
    year-like columns (SUM(enroll_year)/SUM(published_year) are semantic
    garbage). COUNT-only shapes cover the remaining metric-less tables."""
    for c, t, _n, s in table.cols:
        if c != "id" and t == "REAL":
            return c
    for c, t, nullable, s in table.cols:
        if c == "id" or t != "INTEGER" or nullable:
            continue
        if isinstance(s, tuple) and s and s[0] == "FK":
            continue
        if "year" in c.lower():
            continue
        return c
    return None


def _non_null_group_col(table: TableSpec, domain: dict) -> str | None:
    """First NOT NULL enum column, else first NOT NULL TEXT pool column.
    NULL group values would make partition/order semantics contestable —
    the b4cal audit's fairness lesson — so v2 never groups on a nullable col."""
    for c, t, nullable, s in table.cols:
        if c != "id" and t == "TEXT" and not nullable and isinstance(s, str) and s in domain["enum_keys"]:
            return c
    for c, t, nullable, s in table.cols:
        if c != "id" and t == "TEXT" and not nullable and isinstance(s, str):
            return c
    return None


def _non_null_enum_cols(table: TableSpec, domain: dict) -> list[str]:
    return [c for c in table.enum_cols(domain) if _col_nullable(table, c) is False]


def _col_nullable(table: TableSpec, col: str) -> bool | None:
    for c, _t, nullable, _s in table.cols:
        if c == col:
            return nullable
    return None


def _date_cols(table: TableSpec) -> list[str]:
    return [c for c, _t, _n, s in table.cols if isinstance(s, tuple) and bool(s) and s[0] == "DATE"]


def _v2_chains(schema: SchemaSpec) -> list[tuple[TableSpec, TableSpec, TableSpec, str, str]]:
    """(P, C, L, cfk, lfk) 3-table chains with UNAMBIGUOUS paths (the probe #2
    audit's lesson): C has exactly one FK column to P; L has exactly one FK
    column to C; L has no FK directly to P (no redundant shortcut path — the
    clinic prescriptions.patient_id trap); all three tables distinct."""
    by = {t.name: t for t in schema.tables}
    out: list[tuple[TableSpec, TableSpec, TableSpec, str, str]] = []
    for c in schema.tables:
        per_parent: dict[str, list[str]] = {}
        for col, pn in c.fk_map.items():
            if pn in by:
                per_parent.setdefault(pn, []).append(col)
        for pn, cols in per_parent.items():
            if len(cols) != 1 or pn not in by:
                continue
            cfk = cols[0]
            p = by[pn]
            for l in schema.tables:
                l_to_c = [col for col, pnn in l.fk_map.items() if pnn == c.name]
                if len(l_to_c) != 1:
                    continue
                lfk = l_to_c[0]
                if p.name in l.fk_map.values():
                    continue  # shortcut FK leaf->parent would create a second path
                if len({p.name, c.name, l.name}) != 3:
                    continue
                out.append((p, c, l, cfk, lfk))
    return out


def _fanout_options(schema: SchemaSpec) -> list[tuple[TableSpec, list[tuple[str, str]]]]:
    """(parent, [(child, fkcol), ...]) where >= 2 DISTINCT child tables each
    have exactly one FK column to the parent and a summable column — the
    multi-child fan-out trap ([OP] decision 1 item 1)."""
    by = {t.name: t for t in schema.tables}
    kids: dict[str, dict[str, list[str]]] = {}
    for t in schema.tables:
        for col, pn in t.fk_map.items():
            if pn in by:
                kids.setdefault(pn, {}).setdefault(t.name, []).append(col)
    out = []
    for pn, per_child in kids.items():
        eligible = [
            (cn, cols[0])
            for cn, cols in sorted(per_child.items())
            if len(cols) == 1 and _sum_col(by[cn]) is not None
        ]
        if len(eligible) >= 2:
            out.append((by[pn], eligible))
    return out


def gen_b4_v2(
    rng: random.Random, schema: SchemaSpec, subfamily: str, *, wording: str = "v2"
) -> tuple[str, str, list[TableSpec], dict] | None:
    """B4 v2 recipe ([OP] decision 1, design §17): complexity-first upgrade.

    Wording policy (from the §16.6 audit): join paths, output columns + order,
    tie semantics, granularity, NULL policy and ordering are FULLY EXPLICIT;
    SQL syntax is NEVER dictated — outcomes only, no function/CTE/CAST names.
    Complexity classes: multi-child fan-out traps, 3-table composed CTE+window
    pipelines (DENSE_RANK+share / LAG delta), temporal date logic, relational
    division, pairwise self-joins, tie-order-fixed setops. Every gold still
    passes the <10%-of-VM-budget assert in make_item.

    `wording="v3"` ([OP] guard directive, design §18.4/§20) applies the two
    b4cal_v2 defect fixes — question-text ONLY (gold SQL, schemas and rng
    consumption are identical): (1) the delta variant's "the drop" phrasing
    steered models into SQLite-reserved `AS drop` (12/12 delta calls failed —
    100% artifact); (2) "total {metric}" invited business-weighted readings
    (SUM(quantity*unit_price) vs gold SUM(unit_price), share item 0093)."""
    domain = DOMAINS[schema.domain]
    if subfamily == "fanout_agg":
        opts = _fanout_options(schema)
        if not opts:
            return None
        parent, eligible = rng.choice(opts)
        if len(eligible) > 2:
            eligible = rng.sample(eligible, 2)
        (c1_name, fk1), (c2_name, fk2) = eligible
        c1 = by_name(schema, c1_name)
        c2 = by_name(schema, c2_name)
        col1 = _sum_col(c1)
        col2 = _sum_col(c2)
        if col1 is None or col2 is None:
            return None
        sql = (
            f"SELECT p.id, "
            f"(SELECT SUM(c1.{col1}) FROM {c1.name} c1 WHERE c1.{fk1} = p.id) AS total1, "
            f"(SELECT SUM(c2.{col2}) FROM {c2.name} c2 WHERE c2.{fk2} = p.id) AS total2 "
            f"FROM {parent.name} p "
            f"WHERE EXISTS (SELECT 1 FROM {c1.name} c1 WHERE c1.{fk1} = p.id) "
            f"AND EXISTS (SELECT 1 FROM {c2.name} c2 WHERE c2.{fk2} = p.id) "
            f"ORDER BY p.id"
        )
        q = (
            f"For every {parent.name} that has at least one {c1.name} row AND at least one {c2.name} row, "
            f"output exactly one row: the {parent.name} id, the sum of {c1.name}.{col1} across all of its "
            f"{c1.name} rows, and the sum of {c2.name}.{col2} across all of its {c2.name} rows. The two "
            f"sums are computed independently — the row count of one child table must never inflate the "
            f"sum over the other. Order by {parent.name} id ascending."
        )
        return sql, q, [parent, c1, c2], {"subfamily": subfamily}
    if subfamily == "cte_window_pipeline":
        chains = [ch for ch in _v2_chains(schema) if _sum_col(ch[2]) is not None]
        real_chains = [ch for ch in chains if ch[2].amount_col() is not None]
        if not chains:
            return None
        # share variant needs REAL sums (integer division would corrupt it);
        # LAG-delta variant accepts exact INTEGER sums too.
        variant = "share" if rng.random() < 0.5 else "delta"
        pool = real_chains if variant == "share" else chains
        if not pool:
            return None
        p, c, l, cfk, lfk = rng.choice(pool)
        metric = l.amount_col() if variant == "share" else _sum_col(l)
        # v3 wording fix ([OP] guard directive): "sum of the {metric} column values"
        # replaces "total {metric}" (the b4cal_v2 share-0093 business-weighted
        # misreading); v2 text is byte-preserved (frozen set).
        first_sentence_v2 = (
            f"Compute each {c.name}'s total {metric} across its {l.name} rows (only {c.name} rows with "
            f"at least one {l.name} row are considered)."
        )
        first_sentence_v3 = (
            f"For each {c.name} that has at least one {l.name} row, compute the sum of the {metric} "
            f"column values across its {l.name} rows."
        )
        first_sentence = first_sentence_v3 if wording == "v3" else first_sentence_v2
        if variant == "share":
            k = rng.randint(1, 3)
            sql = (
                f"WITH per_c AS (SELECT {lfk} AS cid, SUM({metric}) AS total FROM {l.name} GROUP BY {lfk}), "
                f"ranked AS (SELECT c.{cfk} AS pid, c.id AS cid, pp.total AS total, "
                f"DENSE_RANK() OVER (PARTITION BY c.{cfk} ORDER BY pp.total DESC) AS rnk, "
                f"SUM(pp.total) OVER (PARTITION BY c.{cfk}) AS ptotal "
                f"FROM {c.name} c JOIN per_c pp ON pp.cid = c.id) "
                f"SELECT pid, cid, total, total / ptotal AS share, rnk "
                f"FROM ranked WHERE rnk <= {k} ORDER BY pid, rnk, cid"
            )
            q = (
                f"{first_sentence} Within each {p.name}, rank the considered "
                f"{c.name} rows by that total from largest to smallest; {c.name} rows with equal totals "
                f"share the same rank and the next smaller total receives the next consecutive rank (no "
                f"rank numbers are skipped). The group total is the sum of the ranked totals over ALL "
                f"considered {c.name} rows of that {p.name}, including those below the cut. Keep only the "
                f"considered {c.name} rows whose rank is at most {k}. Output the {p.name} id, the {c.name} "
                f"id, its total, its share of the group total (its total divided by the group total, as a "
                f"real number), and its rank. Order by {p.name} id, then rank, then {c.name} id."
            )
        else:
            sql = (
                f"WITH per_c AS (SELECT {lfk} AS cid, SUM({metric}) AS total FROM {l.name} GROUP BY {lfk}), "
                f"seq AS (SELECT c.{cfk} AS pid, c.id AS cid, pp.total AS total, "
                f"LAG(pp.total) OVER (PARTITION BY c.{cfk} ORDER BY pp.total DESC, c.id) AS prev_total "
                f"FROM {c.name} c JOIN per_c pp ON pp.cid = c.id) "
                f"SELECT pid, cid, total, prev_total - total AS drop_from_prev "
                f"FROM seq WHERE prev_total IS NOT NULL "
                f"ORDER BY pid, total DESC, cid"
            )
            tail_v2 = (
                f"compute how much the previous {c.name} row's total exceeds its own (the drop from the "
                f"previous row). Output the {p.name} id, the {c.name} id, its total, and the drop. Order by "
                f"{p.name} id, then total descending, then {c.name} id."
            )
            tail_v3 = (
                f"compute the amount by which the previous {c.name} row's total exceeds its own. Output "
                f"the {p.name} id, the {c.name} id, its total, and that excess amount. Order by {p.name} "
                f"id, then total descending, then {c.name} id."
            )
            q = (
                f"{first_sentence} Within each {p.name}, order the considered "
                f"{c.name} rows by that total from largest to smallest, breaking ties by {c.name} id "
                f"ascending. For every considered {c.name} row that is not first in its {p.name}, "
                + (tail_v3 if wording == "v3" else tail_v2)
            )
        return sql, q, [p, c, l], {"subfamily": subfamily}
    if subfamily == "temporal_cohort":
        options = []
        for t in schema.tables:
            for d in _date_cols(t):
                options.append((t, d))
        if not options:
            return None
        t, d = rng.choice(options)
        metric = _sum_col(t)
        if rng.random() < 0.5:
            # month cohort
            if metric is not None:
                sql = (
                    f"SELECT strftime('%Y-%m', {d}) AS month, COUNT(*) AS n_rows, SUM({metric}) AS total "
                    f"FROM {t.name} GROUP BY strftime('%Y-%m', {d}) ORDER BY month"
                )
                agg = f", and the sum of {t.name}.{metric} over those rows"
            else:
                sql = f"SELECT strftime('%Y-%m', {d}) AS month, COUNT(*) AS n_rows FROM {t.name} GROUP BY strftime('%Y-%m', {d}) ORDER BY month"
                agg = ""
            q = (
                f"Group the rows of {t.name} by the calendar month (the YYYY-MM prefix of the ISO date) of "
                f"their {d}. For each month containing at least one row, output the month string, the number "
                f"of {t.name} rows in that month{agg}. Order by month ascending."
            )
        else:
            # recency window anchored at the table's most recent date
            n_days = rng.choice([14, 30, 60])
            if metric is not None:
                sql = (
                    f"SELECT COUNT(*) AS n_rows, SUM({metric}) AS total FROM {t.name} "
                    f"WHERE {d} >= (SELECT DATE(MAX({d}), '-{n_days} days') FROM {t.name})"
                )
                q = (
                    f"Let M be the most recent {d} value appearing anywhere in {t.name}. Output the number "
                    f"of {t.name} rows whose {d} is at most {n_days} days before M (the row dated M itself "
                    f"is included), and the sum of {t.name}.{metric} over those rows."
                )
            else:
                sql = (
                    f"SELECT COUNT(*) AS n_rows FROM {t.name} "
                    f"WHERE {d} >= (SELECT DATE(MAX({d}), '-{n_days} days') FROM {t.name})"
                )
                q = (
                    f"Let M be the most recent {d} value appearing anywhere in {t.name}. Output the number "
                    f"of {t.name} rows whose {d} is at most {n_days} days before M (the row dated M itself "
                    f"is included)."
                )
        return sql, q, [t], {"subfamily": subfamily}
    if subfamily == "reldiv":
        chains = [ch for ch in _v2_chains(schema) if _non_null_enum_cols(ch[2], domain)]
        if not chains:
            return None
        p, c, l, cfk, lfk = rng.choice(chains)
        ecol = rng.choice(_non_null_enum_cols(l, domain))
        # co-occurrence feasibility (pure counting over the in-memory rows —
        # deterministic, no float comparisons): need >= 1 parent with both values
        c_id_i, c_cfk_i = c.col_names().index("id"), c.col_names().index(cfk)
        l_lfk_i, l_e_i = l.col_names().index(lfk), l.col_names().index(ecol)
        c_to_p: dict[int, int] = {}
        for r in c.rows:
            c_to_p[r[c_id_i]] = r[c_cfk_i]
        l_vals: dict[int, set] = {}
        for r in l.rows:
            l_vals.setdefault(r[l_lfk_i], set()).add(r[l_e_i])
        p_vals: dict[int, set] = {}
        for cid, vals in l_vals.items():
            pid = c_to_p.get(cid)
            if pid is not None:
                p_vals.setdefault(pid, set()).update(vals)
        all_vals = sorted({v for s in p_vals.values() for v in s if isinstance(v, str) and "'" not in v})
        pairs = []
        for i in range(len(all_vals)):
            for j in range(i + 1, len(all_vals)):
                if any({all_vals[i], all_vals[j]} <= s for s in p_vals.values()):
                    pairs.append((all_vals[i], all_vals[j]))
        if not pairs:
            return None
        v1, v2 = rng.choice(pairs)
        sql = (
            f"SELECT c.{cfk} AS pid FROM {c.name} c JOIN {l.name} l ON l.{lfk} = c.id "
            f"WHERE l.{ecol} IN ({_literal(v1)}, {_literal(v2)}) "
            f"GROUP BY c.{cfk} HAVING COUNT(DISTINCT l.{ecol}) = 2 ORDER BY pid"
        )
        q = (
            f"List the id of every {p.name} that has at least one {l.name} with {ecol} equal to '{v1}' AND "
            f"at least one {l.name} with {ecol} equal to '{v2}', reached through {c.name} (each {c.name} row "
            f"belongs to a {p.name} via {cfk}; each {l.name} row belongs to a {c.name} via {lfk}). Each "
            f"{p.name} id appears exactly once. Order by id ascending."
        )
        return sql, q, [p, c, l], {"subfamily": subfamily}
    if subfamily == "pairwise_selfjoin":
        options = []
        for t in schema.tables:
            amt = t.amount_col()
            if amt is None:
                continue
            g = _non_null_group_col(t, domain)
            if g is None:
                continue
            # feasible threshold from the ACTUAL data (exact IEEE doubles: the
            # Python subtraction equals the SQL one bit-for-bit; the 0.01 margin
            # absorbs rounding so the chosen pair always passes in SQLite too)
            g_i, a_i = t.col_names().index(g), t.col_names().index(amt)
            groups: dict[Any, list[float]] = {}
            for r in t.rows:
                groups.setdefault(r[g_i], []).append(float(r[a_i]))
            pos: list[float] = []
            for vals in groups.values():
                n = len(vals)
                for i in range(n):
                    for j in range(i + 1, n):
                        d = vals[i] - vals[j]
                        if d > 0:
                            pos.append(d)
            if not pos:
                continue
            pos.sort()
            pick = pos[min(int(len(pos) * rng.uniform(0.2, 0.7)), len(pos) - 1)]
            thr = round(pick - 0.01, 2)
            if thr <= 0:
                continue
            options.append((t, g, amt, thr))
        if not options:
            return None
        t, g, amt, thr = rng.choice(options)
        sql = (
            f"SELECT a.{g}, a.id, b.id, a.{amt} - b.{amt} AS gap "
            f"FROM {t.name} a JOIN {t.name} b ON b.{g} = a.{g} AND a.id < b.id "
            f"WHERE a.{amt} - b.{amt} >= {thr} "
            f"ORDER BY a.{g}, a.id, b.id"
        )
        q = (
            f"List every pair of {t.name} rows (a, b) sharing the same {g} value where a.id is smaller than "
            f"b.id and (a.{amt} minus b.{amt}) is at least {thr}. For each pair output the shared {g} value, "
            f"a.id, b.id, and the difference a.{amt} minus b.{amt}. Order by {g}, then a.id, then b.id."
        )
        return sql, q, [t], {"subfamily": subfamily}
    # setops_multi_fk: multi-FK shape with the [OP] item-5 tie-order fix
    # (ORDER BY a.{g}, a.id — unique tie-break; v1 ordered by a.{g} alone over
    # 8-16 distinct values and its tie order was plan-dependent), else the
    # EXCEPT band difference with the corrected ordering wording.
    by = {t.name: t for t in schema.tables}
    multi: list[tuple[TableSpec, TableSpec, str, str]] = []
    for t in schema.tables:
        targets: dict[str, list[str]] = {}
        for col, parent_name in t.fk_map.items():
            targets.setdefault(parent_name, []).append(col)
        for parent_name, cols in sorted(targets.items()):
            if len(cols) >= 2 and parent_name in by:
                multi.append((t, by[parent_name], cols[0], cols[1]))
    if multi:
        child, parent, fk1, fk2 = rng.choice(multi)
        gcols = parent.text_pool_cols()
        if not gcols:
            return None
        g = gcols[0]
        sql = (
            f"SELECT a.{g}, "
            f"(SELECT COUNT(*) FROM {child.name} c WHERE c.{fk1} = a.id) AS first_count, "
            f"(SELECT COUNT(*) FROM {child.name} c WHERE c.{fk2} = a.id) AS second_count "
            f"FROM {parent.name} a "
            f"WHERE EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk1} = a.id) "
            f"AND EXISTS (SELECT 1 FROM {child.name} c WHERE c.{fk2} = a.id) "
            f"ORDER BY a.{g}, a.id"
        )
        q = (
            f"Network analysis: for every {parent.name} that is the target of at least one {child.name} "
            f"via {fk1} AND at least one {child.name} via {fk2}, output its {g}, the number of {child.name} "
            f"rows arriving through {fk1}, and the number arriving through {fk2}. Order by {g}, then by "
            f"{parent.name} id ascending."
        )
        return sql, q, [child, parent], {"subfamily": subfamily}
    opt = _pair_with_amount(rng, schema, domain)
    if opt is None:
        return None
    child, parent, fk, amt, g = opt
    x = round(rng.uniform(20.0, 80.0), 2)
    y = round(x + rng.uniform(50.0, 150.0), 2)
    sql = (
        f"SELECT {fk} FROM {child.name} WHERE {amt} >= {x} "
        f"EXCEPT "
        f"SELECT {fk} FROM {child.name} WHERE {amt} >= {y} "
        f"ORDER BY 1"
    )
    q = (
        f"Set hygiene: list every {parent.name} id that has at least one {child.name} with {amt} greater "
        f"than or equal to {x}, except those {parent.name} ids that also have at least one {child.name} "
        f"with {amt} greater than or equal to {y}. Order the resulting ids in ascending order."
    )
    return sql, q, [child, parent], {"subfamily": subfamily}


def by_name(schema: SchemaSpec, name: str) -> TableSpec:
    for t in schema.tables:
        if t.name == name:
            return t
    raise KeyError(name)


def gen_b4(
    rng: random.Random, schema: SchemaSpec, subfamily: str, *, recipe: str = "v1"
) -> tuple[str, str, list[TableSpec], dict] | None:
    """Recipe dispatcher: v1 = frozen seed-404 set (byte-reproducible);
    v2 = complexity-upgraded set ([OP] decision 1, design §17);
    v3 = v2 with the two b4cal_v2 wording-defect fixes ([OP] guard directive,
    design §18.4/§20 — question-text only; gold SQL/schemas/rng identical)."""
    if recipe == "v2":
        return gen_b4_v2(rng, schema, subfamily)
    if recipe == "v3":
        return gen_b4_v2(rng, schema, subfamily, wording="v3")
    return gen_b4_v1(rng, schema, subfamily)


# --- B5 "birdstyle" recipe ([OP] packet item 2, design §21) ----------------------
#
# Plan-B synthetic extension: BIRD-style dirty TEXT/NULL/case semantics +
# evidence-note prompts, zero-overlap BY CONSTRUCTION (own generator; no BIRD or
# Spider content ever enters). Wording policy inherited from v2/v3: semantics
# fully explicit (output columns + order, tie semantics, NULL policy, ordering);
# SQL syntax never dictated — the EVIDENCE note carries the semantic definition,
# exactly like BIRD's oracle knowledge. The dirty transforms mutate THIS item's
# schema rows in place (fresh per make_item call), so no frozen recipe is
# affected; render_prompt's evidence parameter defaults to None (byte-identical).

B5_SUBFAMILIES = [
    "evidence_metric",
    "case_pad_match",
    "null_sentinel",
    "dirty_grouping",
]

_SENTINEL = "N/A"


def _dirty_text_col(
    rng: random.Random,
    table: TableSpec,
    col: str,
    *,
    case: bool = True,
    pad: bool = True,
    nullify: bool = False,
    sentinel: bool = False,
    frac: float = 0.35,
) -> int:
    """Rewrite col's values in place with dirty variants (random case flips,
    space padding, NULL injection on nullable columns, sentinel strings).
    Deterministic under the caller's rng; returns the touched-row count."""
    idx = table.col_names().index(col)
    nullable = _col_nullable(table, col)
    out = []
    touched = 0
    for r in table.rows:
        row = list(r)
        v = row[idx]
        if isinstance(v, str) and v:
            roll = rng.random()
            if sentinel and roll < frac / 3:
                row[idx] = _SENTINEL
            elif nullify and nullable and roll < 2 * frac / 3:
                row[idx] = None
            else:
                s = v
                if case and rng.random() < frac:
                    s = s.upper() if rng.random() < 0.5 else s.lower()
                if pad and rng.random() < frac:
                    s = " " * rng.randint(1, 2) + s + " " * rng.randint(0, 2)
                row[idx] = s
            touched += 1
        out.append(tuple(row))
    table.rows = out
    return touched


def gen_b5(
    rng: random.Random, schema: SchemaSpec, subfamily: str
) -> tuple[str, str, list[TableSpec], dict] | None:
    """B5 birdstyle generator — returns (sql, question, tables, fam_meta) where
    fam_meta carries {"subfamily", "evidence"}; None = infeasible (retry)."""
    domain = DOMAINS[schema.domain]
    if subfamily == "evidence_metric":
        # Two evidence-defined metric forms (BIRD-style oracle knowledge):
        # (A) row-level ratio of the table's REAL column over a non-FK INTEGER
        #     column (products price/stock, order_items unit_price/quantity,
        #     assignments rate/hours — the schemas carry at most ONE REAL column
        #     per table, so the denominator is an INTEGER measure, never an id);
        # (B) per-group derived average ROUND(SUM(amt)/COUNT(*), 2).
        # Variant drawn by rng; the evidence note carries the definition.
        variant = rng.random() < 0.5
        if variant:
            opts = []
            for t in schema.tables:
                reals = [c for c, ty, _n, _s in t.cols if c != "id" and ty == "REAL"]
                ints = [
                    c
                    for c, ty, nullable, s in t.cols
                    if c != "id"
                    and ty == "INTEGER"
                    and not nullable
                    and not (isinstance(s, tuple) and s and s[0] == "FK")
                    and "year" not in c.lower()
                ]
                if reals and ints:
                    opts.append((t, reals[0], ints[0]))
            if not opts:
                return None
            t, a, b = rng.choice(opts)
            metric = f"{a}_per_{b}"
            thr = round(rng.uniform(0.5, 8.0), 2)
            sql = (
                f"SELECT id, {a}, {b}, ROUND({a} / {b}, 2) AS {metric} FROM {t.name} "
                f"WHERE {a} IS NOT NULL AND {b} IS NOT NULL AND {b} != 0 "
                f"AND ROUND({a} / {b}, 2) >= {thr} ORDER BY id"
            )
            evidence = f"The metric '{metric}' is defined as {a} divided by {b}, rounded to 2 decimal places."
            q = (
                f"For every {t.name} row where both {a} and {b} are present and {b} is not zero, compute the "
                f"metric '{metric}' exactly as the external knowledge defines it. Keep only rows whose metric "
                f"is at least {thr}. Output the {t.name} id, {a}, {b}, and the metric. Order by id ascending."
            )
            return sql, q, [t], {"subfamily": subfamily, "evidence": evidence}
        opts = []
        for t in schema.tables:
            amt = _sum_col(t)
            g = _non_null_group_col(t, domain)
            if amt and g:
                opts.append((t, g, amt))
        if not opts:
            return None
        t, g, amt = rng.choice(opts)
        metric = f"avg_{amt}"
        sql = (
            f"SELECT {g}, COUNT(*) AS n_rows, ROUND(SUM({amt}) / COUNT(*), 2) AS {metric} "
            f"FROM {t.name} GROUP BY {g} ORDER BY {g}"
        )
        evidence = (
            f"The metric '{metric}' is defined as the sum of {amt} divided by the number of {t.name} rows "
            f"in the group, rounded to 2 decimal places."
        )
        q = (
            f"For each {g} group of {t.name} that has at least one row: output the {g}, the number of rows "
            f"in the group, and the metric '{metric}' exactly as the external knowledge defines it. Order "
            f"by {g}."
        )
        return sql, q, [t], {"subfamily": subfamily, "evidence": evidence}
    if subfamily == "case_pad_match":
        opts = []
        for t in schema.tables:
            for c in t.text_pool_cols():
                vals = _distinct_values(t, c)
                if len(vals) >= 2:
                    opts.append((t, c, vals))
        if not opts:
            return None
        t, col, vals = rng.choice(opts)
        v = rng.choice(vals)
        _dirty_text_col(rng, t, col, case=True, pad=True, frac=0.4)
        sql = f"SELECT id FROM {t.name} WHERE UPPER(TRIM({col})) = UPPER(TRIM({_literal(v)})) ORDER BY id"
        evidence = (
            f"Matching on {col} ignores letter case and leading/trailing spaces: '{v.upper()}', "
            f"' {v} ' and '{v}' all refer to the value '{v}'."
        )
        q = (
            f"List the id of every {t.name} row whose {col} refers to '{v}' under the matching rule in "
            f"the external knowledge. Each row appears exactly once. Order by id ascending."
        )
        return sql, q, [t], {"subfamily": subfamily, "evidence": evidence}
    if subfamily == "null_sentinel":
        opts = []
        for t in schema.tables:
            amt = _sum_col(t)
            g = _non_null_group_col(t, domain)
            nullables = [
                c for c, ty, nullable, s in t.cols
                if c != "id" and ty == "TEXT" and nullable and isinstance(s, str)
            ]
            if amt and g and nullables and g not in nullables:
                opts.append((t, g, amt, nullables))
        if not opts:
            return None
        t, g, amt, nullables = rng.choice(opts)
        col = rng.choice(nullables)
        _dirty_text_col(rng, t, col, case=False, pad=False, nullify=True, sentinel=True, frac=0.5)
        prov = f"{col} IS NOT NULL AND {col} != '{_SENTINEL}'"
        sql = (
            f"SELECT {g}, SUM(CASE WHEN {prov} THEN 1 ELSE 0 END) AS n_provided, "
            f"AVG(CASE WHEN {prov} THEN {amt} END) AS avg_{amt} "
            f"FROM {t.name} GROUP BY {g} "
            f"HAVING SUM(CASE WHEN {prov} THEN 1 ELSE 0 END) > 0 ORDER BY {g}"
        )
        evidence = (
            f"In {col}, the value '{_SENTINEL}' and NULL both mean 'not provided' — treat them "
            f"identically and exclude such rows from counts and averages."
        )
        q = (
            f"For each {g} group of {t.name} that has at least one row where {col} was provided (neither "
            f"NULL nor '{_SENTINEL}', per the external knowledge): output the {g}, the number of provided "
            f"rows in the group, and the average of {amt} across those provided rows only (a real number; "
            f"do not round). Order by {g}."
        )
        return sql, q, [t], {"subfamily": subfamily, "evidence": evidence}
    if subfamily == "dirty_grouping":
        opts = []
        for t in schema.tables:
            amt = _sum_col(t)
            g = _non_null_group_col(t, domain)
            if amt and g:
                opts.append((t, g, amt))
        if not opts:
            return None
        t, g, amt = rng.choice(opts)
        _dirty_text_col(rng, t, g, case=True, pad=True, frac=0.45)
        sql = (
            f"SELECT UPPER(TRIM({g})) AS grp, COUNT(*) AS n_rows, SUM({amt}) AS total "
            f"FROM {t.name} GROUP BY UPPER(TRIM({g})) ORDER BY grp"
        )
        evidence = (
            f"Group names are compared ignoring letter case and surrounding spaces, and each group is "
            f"reported under its normalized name (surrounding spaces removed, letters uppercased)."
        )
        q = (
            f"For each distinct group of {t.name} rows under the grouping rule in the external knowledge: "
            f"output the normalized group name, the number of rows in the group, and the sum of {amt} "
            f"across the group's rows. Order by normalized group name."
        )
        return sql, q, [t], {"subfamily": subfamily, "evidence": evidence}
    return None


def gen_recursive(rng: random.Random, schema: SchemaSpec) -> tuple[str, str, list[TableSpec]] | None:
    k = rng.randint(5, 12)
    sql = (
        f"WITH RECURSIVE seq(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM seq WHERE n < {k}) "
        f"SELECT count(*) FROM seq WHERE n % 3 = 0"
    )
    q = f"Using a recursive CTE from 1 to {k}, count how many of those integers are divisible by 3."
    return sql, q, [], {}


GENS = {"B1": gen_b1, "B2": gen_b2, "B3": gen_b3}


def make_item(
    rng: random.Random,
    seed: int,
    index: int,
    band: str,
    suite: str,
    *,
    small: bool,
    allow_recursive: bool,
    rows: tuple[int, int] | None = None,
    subfamily: str | None = None,
    b4_recipe: str = "v1",
) -> dict | None:
    schema = build_schema(rng, small=small, rows=rows)
    if band == "B4":
        produced = gen_b4(rng, schema, subfamily or "window_topn", recipe=b4_recipe)
    elif band == "B5":
        produced = gen_b5(rng, schema, subfamily or B5_SUBFAMILIES[0])
    elif band == "B3" and allow_recursive and rng.random() < 0.25:
        produced = gen_recursive(rng, schema)
    else:
        produced = GENS[band](rng, schema)
    if produced is None:
        return None
    sql, question, tables, fam_meta = produced
    db_bytes = build_db_bytes(schema)
    gold = execute_readonly(db_bytes, sql)
    if not gold.passed:
        return None  # generator QA: a query that does not execute is not emitted
    if not gold.rows:
        return None  # [OP] audit blocker 4: empty gold results are never emitted
    if band in ("B4", "B5") and (gold.vm_invocations or 0) >= VM_BUDGET_INVOCATIONS // 10:
        return None  # [OP] fix #3: B4/B5 golds must run well under 10% of the VM budget
    # Answer-leak QA ([OP] audit blocker 4): B1 gold rowids must not all sit
    # inside the sampled prefix. The family supplies the exact rowid query (no
    # SQL parsing), covering EVERY B1 variant — the v1 projected-column check
    # silently skipped unordered B1.
    if band == "B1" and fam_meta.get("leak") and tables:
        rowids_verdict = execute_readonly(db_bytes, fam_meta["leak"])
        if not rowids_verdict.passed:
            return None
        gold_ids = {r[0] for r in rowids_verdict.rows}
        sampled_ids = {r[0] for r in sample_rows(tables[0], SAMPLE_N)}
        if gold_ids and gold_ids <= sampled_ids:
            return None
    evidence = fam_meta.get("evidence") if band == "B5" else None
    item = {
        "item_id": f"{band.lower()}-{seed}-{index:04d}",
        "band": band,
        "seed": seed,
        "suite": suite,  # stamped per item ([OP] audit blocker 1)
        "domain": schema.domain,
        "question": question,
        "prompt": render_prompt(schema, question, evidence=evidence),
        "gold_sql": sql,
        "gold_rows": [list(r) for r in gold.rows],
        "ordered": gold_is_ranking(sql),
        "tables": [t.name for t in tables],
        "db_sha256": hashlib.sha256(db_bytes).hexdigest(),
        "db_file": f"dbs/{band.lower()}-{seed}-{index:04d}.sqlite",
    }
    if band == "B4":
        # B4-only field: keeping the key OFF non-B4 items preserves the frozen
        # B1-B3 items.jsonl byte-identity (the seed-303 probe set stays
        # reproducible with the exact data bytes probe #2 measured).
        item["subfamily"] = fam_meta.get("subfamily")
    if band == "B5":
        # B5-only fields: same freeze discipline — non-B5 items stay byte-identical.
        item["subfamily"] = fam_meta.get("subfamily")
        item["evidence"] = evidence
    item["_db_bytes"] = db_bytes  # stripped before writing; kept for self-check
    return item


def self_check(item: dict, db_bytes: bytes) -> bool:
    fenced = f"```sql\n{item['gold_sql']}\n```"
    verdict = verify_item(
        db_bytes, fenced, item["gold_rows"], ordered=item["ordered"], gold_sql=item["gold_sql"]
    )
    return verdict.passed


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_dataset(items: list[dict], out: Path, meta: dict) -> str:
    out.mkdir(parents=True, exist_ok=True)
    (out / "dbs").mkdir(exist_ok=True)
    records = []
    for item in items:
        db_bytes = item.pop("_db_bytes")
        (out / item["db_file"]).write_bytes(db_bytes)
        records.append(item)
    items_path = out / "items.jsonl"
    with items_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
    files = {rec["db_file"]: sha256_file(out / rec["db_file"]) for rec in records}
    files["items.jsonl"] = sha256_file(items_path)
    manifest = {**meta, "files": files}
    manifest["dataset_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    (out / "MANIFEST.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest["dataset_sha256"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--count", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--suite", default="train", choices=["train", "dev", "fresh", "probe", "canary"])
    ap.add_argument("--small", action="store_true", help="tiny tables (8-20 rows) for smoke runs")
    ap.add_argument("--allow-recursive", action="store_true", help="emit the B3 recursive-CTE variant (default off)")
    ap.add_argument("--bands", default="B1,B2,B3", help="comma list of bands to emit (B4/B5 available; B5 = birdstyle dirty-semantics + evidence prompts, [OP] packet item 2; default B1,B2,B3)")
    ap.add_argument("--b4-recipe", default="v1", choices=["v1", "v2", "v3"], help="B4 generator recipe: v1 = frozen seed-404 calibration set (byte-reproducible); v2 = complexity-upgraded ([OP] decision 1, design §17); v3 = v2 + the two b4cal_v2 wording-defect fixes (design §18.4/§20)")
    ap.add_argument("--exclude-subfamilies", default="", help="comma list of B4 subfamilies to SKIP — the training-generation holdout enforcement ([OP] decision 1 item 6; e.g. temporal_cohort,reldiv). The calibration probe (suite=probe) must NOT exclude: it measures every subfamily.")
    ap.add_argument("--row-range", default=None, help="lo-hi rows per table (e.g. 100-400 for B4 runs); default: 8-20 with --small, else 40-160")
    ap.add_argument("--preview", action="store_true", help="print the first prompt for contract review")
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)  # plain int seed: deterministic across processes
    items: list[dict] = []
    index = 0
    attempts = 0
    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    rows_range: tuple[int, int] | None = None
    if args.row_range:
        _lo, _hi = args.row_range.split("-")
        rows_range = (int(_lo), int(_hi))
    pool = B4_SUBFAMILIES if args.b4_recipe == "v1" else B4_V2_POOL
    excluded = {s.strip() for s in args.exclude_subfamilies.split(",") if s.strip()}
    while len(items) < args.count and attempts < args.count * 8:
        band = bands[index % len(bands)]
        attempts += 1
        if band == "B4":
            subfamily = pool[index % len(pool)]
        elif band == "B5":
            subfamily = B5_SUBFAMILIES[index % len(B5_SUBFAMILIES)]
        else:
            subfamily = None
        if subfamily is not None and subfamily in excluded:
            index += 1  # holdout enforcement: skip, do not emit
            continue
        item = make_item(
            rng,
            args.seed,
            index,
            band,
            args.suite,
            small=args.small,
            allow_recursive=args.allow_recursive,
            rows=rows_range,
            subfamily=subfamily,
            b4_recipe=args.b4_recipe,
        )
        index += 1
        if item is None:
            continue
        if not self_check(item, item["_db_bytes"]):
            print(f"SELF-CHECK FAILED for {item['item_id']}", file=sys.stderr)
            return 2
        items.append(item)

    domain_counts: dict[str, int] = {}
    subfamily_counts: dict[str, int] = {}
    for item in items:
        domain_counts[item["domain"]] = domain_counts.get(item["domain"], 0) + 1
        sf = item.get("subfamily")
        if sf:
            subfamily_counts[sf] = subfamily_counts.get(sf, 0) + 1
    meta = {
        # v1/v2-recipe meta stays BYTE-STABLE (the frozen seed-303 B1-B3 set,
        # the seed-404 B4-v1 set, and the seed-505 B4-v2 set reproduce their
        # exact staged MANIFESTs); v3 adds the recipe/holdout keys below.
        "generator": "ft_meta/pipeline/generate_data.py (v6, + B5 birdstyle)"
        if "B5" in bands
        else (
            "ft_meta/pipeline/generate_data.py (v3, audit-fixed + B4)"
            if args.b4_recipe == "v1"
            else ("ft_meta/pipeline/generate_data.py (v4, B4 v2 complexity-upgraded)" if args.b4_recipe == "v2" else "ft_meta/pipeline/generate_data.py (v5, B4 v3 wording-fixed)")
        ),
        "seed": args.seed,
        "suite": args.suite,
        "count": len(items),
        "bands": {b: sum(1 for i in items if i["band"] == b) for b in bands},
        "subfamilies": subfamily_counts,
        "row_range": list(rows_range) if rows_range else None,
        "domains": domain_counts,
        "sample_n": SAMPLE_N,
        "small": bool(args.small),
        "allow_recursive": bool(args.allow_recursive),
    }
    if args.b4_recipe != "v1":
        meta["b4_recipe"] = args.b4_recipe
        meta["exclude_subfamilies"] = sorted(excluded)
        meta["b4_v2_holdout"] = list(B4_V2_HOLDOUT_SUBFAMILIES)
    dataset_sha = write_dataset(items, args.out, meta)
    print(json.dumps(meta, sort_keys=True))
    print(f"dataset_sha256={dataset_sha}")
    if args.preview and items:
        print("--- first prompt ---")
        print(items[0]["prompt"])
        print("--- end first prompt ---")
    return 0


if __name__ == "__main__":
    sys.exit(main())
