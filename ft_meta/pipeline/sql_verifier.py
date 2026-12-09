"""ft-meta lane: deterministic SQL execution-equivalence verifier.

Locked semantics: ``halo-competition/ft_meta/PHASE1_DESIGN.md`` v2.1, sections 4
and 4.1 (pre-registered before the base-gap probe; any amendment is re-registered
there first, never silently here).

Empirical grounding (probe readback, python 3.14.2 / sqlite 3.54.1, Dec 4-5 2026):

- authorizer callback arity = 5: ``(action, arg1, arg2, arg3, arg4)``;
- a plain SELECT emits action codes {20 READ, 21 SELECT}; a ``WITH RECURSIVE``
  CTE adds {33 RECURSIVE} (plus 31 FUNCTION for aggregate calls) -- hence the
  v2.1 four-code whitelist, all read-only execution codes;
- ``conn.execute()`` natively rejects multi-statement strings
  (``ProgrammingError``); a lone trailing semicolon is fine;
- ``Connection.deserialize`` exists (3.11+); the DB bytes load BEFORE the
  authorizer is armed;
- progress handler at interval 10^4: a 200k-row recursive scan = 340
  invocations (~3.4M VM instructions), so the locked 5e7 budget carries ~15x
  headroom over that heavy scan.

Determinism: ``verify_item`` is a pure function of (db_bytes, candidate_text,
gold_rows, ordered) -- no clock, no RNG, no network. Same inputs give
byte-identical verdicts across processes (golden suite proves it).
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

# --- Locked constants (PHASE1_DESIGN.md v2.1 section 4.1) ---------------------

AUTHORIZER_WHITELIST = frozenset(
    {
        sqlite3.SQLITE_READ,  # 20
        sqlite3.SQLITE_SELECT,  # 21
        sqlite3.SQLITE_FUNCTION,  # 31
        sqlite3.SQLITE_RECURSIVE,  # 33 -- v2.1 registered amendment
    }
)
PROGRESS_HANDLER_INTERVAL = 10_000  # VM instructions between handler calls
VM_BUDGET_INVOCATIONS = 5_000  # 5_000 x 10_000 = 5e7 VM-instruction budget
ROW_CAP = 10_000
FLOAT_DECIMALS = 4  # round(x, 4) on both sides (1e-4), locked

# Exactly one fenced block: one opener + one closer marker, and the opener must
# be a ```sql fence. Any other fence (a second block, a bare ``` block, a ~~~
# block) is refused -- "multi-statement / multi-block refused" (section 4.2).
_ANY_FENCE_RE = re.compile(r"(```|~~~)")
_SQL_FENCE_RE = re.compile(r"```sql[ \t]*\r?\n(.*?)```", re.DOTALL)
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)


@dataclass(frozen=True)
class Verdict:
    """One verification outcome. ``reason`` is "pass" or a stable failure code.

    ``vm_invocations`` (progress-handler calls, ``None`` when not measured)
    powers the B4 budget self-check: every B4 gold must run well under the
    5e7-instruction budget ([OP] fix #3)."""

    passed: bool
    reason: str
    rows: tuple[tuple[Any, ...], ...] = ()
    vm_invocations: int | None = None


def normalize_value(value: Any) -> Any:
    """Locked normalization (section 4.1): NULL distinct from 0 and ""; ints and
    exact floats equal (5 == 5.0); floats rounded to 4 decimals; blobs as hex
    text; strings exact (no case folding). Pure and hashable."""
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        # [OP] audit blocker 2: `SELECT 1e309` yields float('inf'); int(inf)
        # raises OverflowError outside any sqlite3.Error guard. Non-finite
        # floats normalize to deterministic text tokens ("inf"/"-inf"/"nan").
        if not math.isfinite(value):
            return repr(value)
        rounded = round(value, FLOAT_DECIMALS)  # banker's rounding on ties: deterministic
        if rounded == int(rounded):
            return int(rounded)
        return rounded
    if isinstance(value, (bytes, bytearray, memoryview)):
        # [OP] audit B3: tag blobs so ("blob", hex) can never equal a TEXT hex.
        return ("blob", bytes(value).hex())
    if isinstance(value, (list, tuple)) and len(value) == 2 and value[0] == "blob" and isinstance(value[1], str):
        # Idempotence guard: an already-tagged blob (tuple in memory, list after
        # a JSON round-trip of gold_rows) normalizes to itself, so compare_rows'
        # re-normalization and the generator's self-check stay stable.
        return ("blob", value[1])
    return str(value)


def extract_sql(text: str | None) -> tuple[str | None, str | None]:
    """Return ``(sql, None)`` on success or ``(None, refusal_code)``.

    Strict: exactly one fenced block, opened by a ```sql fence. No regex salvage
    of unfenced SQL (section 4.2)."""
    if text is None:
        return None, "no-content"
    if len(_ANY_FENCE_RE.findall(text)) != 2:
        return None, "not-exactly-one-fenced-block"
    match = _SQL_FENCE_RE.search(text)
    if match is None:
        return None, "fence-not-sql"
    sql = match.group(1).strip()
    if not sql:
        # [OP] audit blocker 2: an empty fence must never reach execute.
        return None, "empty-sql"
    return sql, None


def _authorizer(action: int, *_args: Any) -> int:
    """Arity 5 per the probe; everything outside the locked whitelist is denied."""
    if action in AUTHORIZER_WHITELIST:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute_readonly(
    db_bytes: bytes,
    sql: str,
    *,
    row_cap: int = ROW_CAP,
    vm_budget: int = VM_BUDGET_INVOCATIONS,
    handler_interval: int = PROGRESS_HANDLER_INTERVAL,
) -> Verdict:
    """Run one read-only statement on ``db_bytes`` and return normalized rows.

    Load order (locked): connect in-memory -> deserialize the DB -> arm the
    authorizer -> arm the progress handler -> execute. Any refusal, abort, cap
    breach, or error is a fail verdict with a stable code, never a raise.
    """
    conn = sqlite3.connect(":memory:")
    try:
        try:
            conn.deserialize(db_bytes)
        except sqlite3.Error as exc:
            return Verdict(False, f"db-load-error:{type(exc).__name__}")
        budget = {"calls": 0, "exceeded": False}

        def progress() -> int:
            budget["calls"] += 1
            if budget["calls"] > vm_budget:
                budget["exceeded"] = True
                return 1  # interrupt the VM
            return 0

        conn.set_authorizer(_authorizer)
        conn.set_progress_handler(progress, handler_interval)
        try:
            cursor = conn.execute(sql)  # native single-statement check
            if cursor.description is None:
                # [OP] audit blocker 2: conn.execute("") and comment-only SQL do
                # not raise in CPython sqlite3 -- they succeed with no result
                # set, which against a 0-row gold would be a vacuous reward-1.0
                # pass. Any statement without a result set is a fail.
                return Verdict(False, "no-result-set")
            rows = cursor.fetchmany(row_cap + 1)
        except sqlite3.ProgrammingError:
            return Verdict(False, "multi-statement-or-empty")
        except sqlite3.Error as exc:
            if budget["exceeded"]:
                return Verdict(False, "vm-budget-exceeded")
            if "not authorized" in str(exc).lower():
                return Verdict(False, "authorization-denied")
            return Verdict(False, f"sql-error:{type(exc).__name__}")
        if len(rows) > row_cap:
            return Verdict(False, "row-cap-exceeded")
        normalized = tuple(tuple(normalize_value(v) for v in row) for row in rows)
        return Verdict(True, "ok", normalized, vm_invocations=budget["calls"])
    finally:
        conn.close()


# --- ood_real column-order amendment (PHASE1_DESIGN.md §17, [OP] decision 3,
# pre-registered Dec 5 2026) -------------------------------------------------
# The official Spider checker is table-level column-order-insensitive. When
# `column_permutation` is True (ood_real ONLY — parametric bands stay strictly
# positional), a candidate passes iff ONE consistent column permutation explains
# EVERY row. [OP] explicitly rejected per-row sorted-value comparison: sorting
# each row independently would allow one row's columns swapped while another's
# are not (false positives). Default False keeps the locked §4.1 behavior
# byte-identical for B1-B4.

PERM_DERIVATION_CAP = 4096  # cap on permutations explored per derivation row


def _perms_for_row(gold_row: Sequence[Any], cand_row: Sequence[Any]) -> list[tuple[int, ...]]:
    """All permutations π (gold column j reads candidate column π[j]) with
    cand_row[π[j]] == gold_row[j] for every j. Pruned DFS, capped."""
    n = len(gold_row)
    out: list[tuple[int, ...]] = []
    mapping: list[int] = []
    used: set[int] = set()

    def rec(j: int) -> None:
        if len(out) >= PERM_DERIVATION_CAP:
            return
        if j == n:
            out.append(tuple(mapping))
            return
        v = gold_row[j]
        for k in range(n):
            if k not in used and cand_row[k] == v:
                used.add(k)
                mapping.append(k)
                rec(j + 1)
                mapping.pop()
                used.discard(k)

    rec(0)
    return out


def _permuted(rows: Sequence[Sequence[Any]], perm: Sequence[int]) -> tuple[tuple[Any, ...], ...]:
    return tuple(tuple(r[j] for j in perm) for r in rows)


def _perm_passes(gold: tuple[tuple[Any, ...], ...], cand_rows: tuple[tuple[Any, ...], ...], *, ordered: bool) -> bool:
    """Does ONE consistent column permutation make the candidate equal to gold?

    Ordered: the permutation is derived from row 0 (complete — row 0 must match
    under any valid π) and tested against every row. Multiset: gold[0] must
    appear in the permuted candidate multiset, so pairing gold[0] with EACH
    candidate row derives a complete permutation set."""
    if not cand_rows or not gold:
        return False
    n = len(gold[0])
    if any(len(r) != n for r in cand_rows):
        return False
    if ordered:
        for perm in _perms_for_row(gold[0], cand_rows[0]):
            if _permuted(cand_rows, perm) == gold:
                return True
        return False
    for cand_row in cand_rows:
        for perm in _perms_for_row(gold[0], cand_row):
            if Counter(_permuted(cand_rows, perm)) == Counter(gold):
                return True
    return False


def compare_rows(
    gold_rows: Sequence[Sequence[Any]],
    candidate: Verdict,
    *,
    ordered: bool,
    column_permutation: bool = False,
) -> Verdict:
    """Locked equivalence (section 4.1): values only (column names never
    compared); multiset when unordered, ordered list when the gold query ranks.
    ``column_permutation`` (ood_real amendment, §17) additionally accepts a
    single consistent column permutation across all rows; default False keeps
    the locked positional semantics."""
    if not candidate.passed:
        return candidate
    gold = tuple(tuple(normalize_value(v) for v in row) for row in gold_rows)
    if ordered:
        if gold == candidate.rows:
            return Verdict(True, "pass")
        if column_permutation and _perm_passes(gold, candidate.rows, ordered=True):
            return Verdict(True, "pass")
        return Verdict(False, "ordered-mismatch")
    if Counter(gold) == Counter(candidate.rows):
        return Verdict(True, "pass")
    if column_permutation and _perm_passes(gold, candidate.rows, ordered=False):
        return Verdict(True, "pass")
    return Verdict(False, "multiset-mismatch")


def _strip_parens_and_literals(sql: str) -> str:
    """Remove string literals and every parenthesized group (literal-aware,
    single pass) so ORDER BY detection sees only outer-level clauses.

    [OP] audit B3: window functions (``OVER (PARTITION BY ... ORDER BY ...)``)
    and inner subquery/CTE ORDER BYs must not mark a gold query as ranking."""
    out: list[str] = []
    depth = 0
    in_string = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if in_string:
            if ch == "'":
                if i + 1 < len(sql) and sql[i + 1] == "'":
                    i += 1  # escaped quote: skip both
                else:
                    in_string = False
            i += 1
            continue
        if ch == "'":
            in_string = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
        i += 1
    return "".join(out)


def gold_is_ranking(sql: str) -> bool:
    """``ood_real`` fallback (no generator metadata): a gold query whose OUTER
    level carries ORDER BY compares as an ordered list. Window-function and
    subquery/CTE ORDER BYs are stripped first ([OP] audit B3; re-checked
    explicitly against Spider/BIRD gold SQL during V11)."""
    return _ORDER_BY_RE.search(_strip_parens_and_literals(sql)) is not None


def verify_item(
    db_bytes: bytes,
    candidate_text: str,
    gold_rows: Sequence[Sequence[Any]],
    *,
    ordered: bool | None = None,
    gold_sql: str = "",
    row_cap: int = ROW_CAP,
    vm_budget: int = VM_BUDGET_INVOCATIONS,
    handler_interval: int = PROGRESS_HANDLER_INTERVAL,
    column_permutation: bool = False,
) -> Verdict:
    """Full locked pipeline: extract -> execute -> compare. ``ordered`` defaults
    to the gold query's ORDER BY presence when not given explicitly.
    ``column_permutation`` (ood_real amendment §17) defaults OFF — parametric
    bands keep the locked positional semantics unless the CLI opts in for
    ood_real rows only."""
    if ordered is None:
        ordered = gold_is_ranking(gold_sql)
    sql, refusal = extract_sql(candidate_text)
    if sql is None:
        return Verdict(False, f"extract:{refusal}")
    candidate = execute_readonly(
        db_bytes,
        sql,
        row_cap=row_cap,
        vm_budget=vm_budget,
        handler_interval=handler_interval,
    )
    if not candidate.passed:
        return candidate
    return compare_rows(gold_rows, candidate, ordered=ordered, column_permutation=column_permutation)


def reward(verdict: Verdict) -> float:
    """The Stage-2/3 reward mapping: pass = 1.0, fail = 0.0 (section 4.6)."""
    return 1.0 if verdict.passed else 0.0
