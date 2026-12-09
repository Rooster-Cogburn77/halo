"""Golden suite for the ft-meta SQL verifier (PHASE1_DESIGN.md v2.1 §4.7).

Standalone script -- no pytest dependency. Run with the halo venv python:

    python ft_meta/pipeline/test_sql_verifier_golden.py

Exit code 0 = every case passes, 1 = any failure. Output carries no timestamps,
so two runs are byte-identical (the cross-process determinism proof is a shell
diff of two runs; see README.md).

Every case maps to a locked rule in §4/§4.1:

  0  whitelist constants are exactly {READ=20, SELECT=21, FUNCTION=31, RECURSIVE=33}
  1  happy path: identical SQL in one ```sql fence passes
  2  column-name insensitivity: AS aliases do not fail a valid query
  3  multiset (unordered gold): row order and row-set differences
  4  ordered (ranking gold): ORDER BY presence makes comparison ordered
  5  int == exact float (5 == 5.0) and the 1e-4 rounding boundary
  6  NULL distinct from 0 and ""
  7  extraction: no fence / two fences / bare fence / trailing semicolon /
     multi-statement / semicolon inside a string literal
  8  safety: DROP and ATTACH are denied by the authorizer, not by regex
  9  row cap and VM-instruction budget mechanisms
  10 recursive-CTE regression control for the v2.1 whitelist amendment
  11 in-process determinism (same inputs -> identical verdicts)
  12 audit regression controls ([OP] audit, Dec 5): empty-fence / comment-only
     vacuous-pass impossibility, inf/NaN normalization (no OverflowError crash),
     blob tagging distinct from TEXT, and window-function / CTE-inner /
     literal ORDER BY not marking a gold query as ranking
  13 ood_real column-order amendment ([OP] decision 3, design §17): one
      consistent column permutation across ALL rows may pass; per-row
      inconsistent swaps must FAIL (the banned false positive); default-off
      keeps parametric bands positional
"""

from __future__ import annotations

import sqlite3
import sys

from sql_verifier import (
    AUTHORIZER_WHITELIST,
    ROW_CAP,
    Verdict,
    compare_rows,
    execute_readonly,
    extract_sql,
    gold_is_ranking,
    normalize_value,
    reward,
    verify_item,
)

FAILURES: list[str] = []


def report(case: str, ok: bool, detail: str = "") -> None:
    print(f"case {case} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(case)


def expect(
    case: str,
    verdict: Verdict,
    want_pass: bool,
    want_reason_prefix: str = "",
) -> None:
    ok = verdict.passed is want_pass and (
        not want_reason_prefix or verdict.reason.startswith(want_reason_prefix)
    )
    report(case, ok, f"(passed={verdict.passed} reason={verdict.reason})")


# --- Fixed fixture DB (hand-written, deterministic) ---------------------------

DDL = [
    """CREATE TABLE customers(id INTEGER PRIMARY KEY, name TEXT, city TEXT)""",
    """CREATE TABLE orders(id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, amount REAL, note TEXT)""",
]

ROWS = {
    "customers": [
        (1, "Ana Ruiz", "DFW"),
        (2, "Bo Chen", "IAD"),
        (3, "Cy Okoro", "DFW"),
        (4, "Di Martinez", None),
    ],
    "orders": [
        (1, 1, "SHIPPED", 10.0, "a;b"),  # semicolon inside a string literal
        (2, 1, "SHIPPED", 20.5, None),  # NULL note
        (3, 2, "PENDING", 5.0, "w"),
        (4, 2, "SHIPPED", 30.25, "x"),
        (5, 3, "CANCELLED", 7.123456, "y"),  # rounds to 7.1235 at 4 decimals
        (6, 3, "SHIPPED", 7.1234, "z"),  # stays 7.1234 -> distinct from row 5
        (7, 4, "PENDING", 5, None),  # int-valued amount
        (8, 4, "SHIPPED", 6, "v"),
    ],
}


def build_db() -> bytes:
    if not hasattr(sqlite3.Connection, "serialize"):
        raise RuntimeError("sqlite3.Connection.serialize missing (needs Python 3.11+)")
    conn = sqlite3.connect(":memory:")
    for ddl in DDL:
        conn.execute(ddl)
    conn.executemany("INSERT INTO customers VALUES (?,?,?)", ROWS["customers"])
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", ROWS["orders"])
    conn.commit()
    data = conn.serialize()
    conn.close()
    return data


DB = build_db()


def fenced(sql: str) -> str:
    return f"```sql\n{sql}\n```"


def rows_of(sql: str):
    verdict = execute_readonly(DB, sql)
    assert verdict.passed, verdict
    return verdict.rows


def case_whitelist() -> None:
    want = {20, 21, 31, 33}
    got = {int(code) for code in AUTHORIZER_WHITELIST}
    report("00-whitelist-constants", got == want, f"(got={sorted(got)} want={sorted(want)})")


def case_happy_path() -> None:
    gold = "SELECT status, amount FROM orders WHERE customer_id = 1"
    gold_rows = rows_of(gold)
    expect("01-happy-path", verify_item(DB, fenced(gold), gold_rows), True)


def case_alias_insensitive() -> None:
    gold = "SELECT status, amount FROM orders WHERE customer_id = 1"
    gold_rows = rows_of(gold)
    cand = "SELECT status AS s, amount AS amt FROM orders WHERE customer_id = 1"
    expect("02-alias-insensitive", verify_item(DB, fenced(cand), gold_rows), True)


def case_multiset_unordered() -> None:
    gold = "SELECT status FROM orders WHERE customer_id = 2"
    gold_rows = rows_of(gold)
    reordered = "SELECT status FROM orders WHERE customer_id = 2 ORDER BY status DESC"
    expect(
        "03a-multiset-order-irrelevant",
        verify_item(DB, fenced(reordered), gold_rows, ordered=False),
        True,
    )
    subset = "SELECT status FROM orders WHERE customer_id = 2 AND status = 'SHIPPED'"
    expect(
        "03b-multiset-subset-fails",
        verify_item(DB, fenced(subset), gold_rows, ordered=False),
        False,
        "multiset-mismatch",
    )


def case_ordered_ranking() -> None:
    gold = "SELECT city, id FROM customers ORDER BY city, id"
    gold_rows = rows_of(gold)
    report("04a-ranking-detection", gold_is_ranking(gold) is True)
    expect("04b-ordered-same", verify_item(DB, fenced(gold), gold_rows, gold_sql=gold), True)
    shuffled = "SELECT city, id FROM customers ORDER BY city DESC, id DESC"
    expect(
        "04c-ordered-shuffled-fails",
        verify_item(DB, fenced(shuffled), gold_rows, gold_sql=gold),
        False,
        "ordered-mismatch",
    )


def case_int_float_and_rounding() -> None:
    # 5 == 5.0: gold returns REAL 5.0 -> normalized to int 5; candidate CASTs to INTEGER.
    gold = "SELECT amount FROM orders WHERE id = 3"
    gold_rows = rows_of(gold)
    report("05a-gold-normalized", gold_rows == ((5,),), f"(got={gold_rows})")
    cand = "SELECT CAST(amount AS INTEGER) FROM orders WHERE id = 3"
    expect("05b-int-equals-exact-float", verify_item(DB, fenced(cand), gold_rows), True)
    # 1e-4 boundary: row 5 rounds to 7.1235; row 6 stays 7.1234 -> mismatch.
    gold5 = "SELECT amount FROM orders WHERE id = 5"
    gold5_rows = rows_of(gold5)
    report("05c-rounding-applied", gold5_rows == ((7.1235,),), f"(got={gold5_rows})")
    cand6 = "SELECT amount FROM orders WHERE id = 6"
    expect(
        "05d-float-boundary-fails",
        verify_item(DB, fenced(cand6), gold5_rows),
        False,
        "multiset-mismatch",
    )


def case_null_distinct() -> None:
    gold = "SELECT note FROM orders WHERE id = 2"
    gold_rows = rows_of(gold)
    report("06a-gold-is-null", gold_rows == ((None,),), f"(got={gold_rows})")
    expect("06b-null-equals-null", verify_item(DB, fenced(gold), gold_rows), True)
    empty = "SELECT COALESCE(note, '') FROM orders WHERE id = 2"
    expect(
        "06c-null-vs-empty-string-fails",
        verify_item(DB, fenced(empty), gold_rows),
        False,
        "multiset-mismatch",
    )
    zero = "SELECT COALESCE(note, 0) FROM orders WHERE id = 2"
    expect(
        "06d-null-vs-zero-fails",
        verify_item(DB, fenced(zero), gold_rows),
        False,
        "multiset-mismatch",
    )


def case_extraction() -> None:
    gold = "SELECT status FROM orders WHERE id = 1"
    gold_rows = rows_of(gold)
    expect("07a-no-fence", verify_item(DB, gold, gold_rows), False, "extract:")
    two = fenced(gold) + "\n```sql\nSELECT 1\n```"
    expect("07b-two-fences", verify_item(DB, two, gold_rows), False, "extract:")
    bare = "```\nSELECT status FROM orders WHERE id = 1\n```"
    expect("07c-bare-fence", verify_item(DB, bare, gold_rows), False, "extract:")
    trailing = fenced("SELECT status FROM orders WHERE id = 1;")
    expect("07d-trailing-semicolon-ok", verify_item(DB, trailing, gold_rows), True)
    multi = fenced("SELECT 1; SELECT 2")
    expect("07e-multi-statement", verify_item(DB, multi, gold_rows), False, "multi-statement")
    # [OP] micro-note: a semicolon inside a string literal must survive
    # (native single-statement check, not ';' splitting).
    lit = fenced("SELECT note FROM orders WHERE id = 1")
    lit_rows = (("a;b",),)
    expect("07f-semicolon-in-literal", verify_item(DB, lit, lit_rows), True)
    sql, refusal = extract_sql("no fences here")
    report("07g-extract-refusal-code", sql is None and refusal == "not-exactly-one-fenced-block", f"(refusal={refusal})")


def case_safety() -> None:
    expect("08a-drop-denied", verify_item(DB, fenced("DROP TABLE orders"), ()), False, "authorization-denied")
    expect(
        "08b-attach-denied",
        verify_item(DB, fenced("ATTACH DATABASE ':memory:' AS x"), ()),
        False,
        "authorization-denied",
    )
    expect(
        "08c-update-denied",
        verify_item(DB, fenced("UPDATE orders SET amount = 0"), ()),
        False,
        "authorization-denied",
    )


def case_caps_and_budget() -> None:
    wide = "SELECT id, customer_id, status, amount, note FROM orders"
    expect(
        "09a-row-cap",
        verify_item(DB, fenced(wide), (), row_cap=5),
        False,
        "row-cap-exceeded",
    )
    heavy = (
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n < 5000000) "
        "SELECT count(*) FROM r"
    )
    expect(
        "09b-vm-budget",
        verify_item(DB, fenced(heavy), (), vm_budget=20, handler_interval=1000),
        False,
        "vm-budget-exceeded",
    )


def case_recursive_cte_allowed() -> None:
    # v2.1 regression control: a legitimate read-only recursive CTE must pass
    # under the locked whitelist (SQLITE_RECURSIVE=33). If the whitelist is ever
    # narrowed, this case fails immediately.
    gold = (
        "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n+1 FROM r WHERE n < 3) "
        "SELECT count(*) FROM r"
    )
    gold_rows = rows_of(gold)
    report("10a-recursive-gold", gold_rows == ((3,),), f"(got={gold_rows})")
    expect("10b-recursive-cte-passes", verify_item(DB, fenced(gold), gold_rows), True)


def case_determinism() -> None:
    gold = "SELECT status, amount FROM orders WHERE customer_id = 3"
    gold_rows = rows_of(gold)
    first = verify_item(DB, fenced(gold), gold_rows)
    second = verify_item(DB, fenced(gold), gold_rows)
    report(
        "11-in-process-determinism",
        first == second and first.passed,
        f"(v1={first} v2={second})",
    )


def case_audit_fixes() -> None:
    """[OP] audit blocker 2 + B3 regression controls (Dec 5)."""
    # Empty gold + empty/comment fence: the vacuous reward-1.0 pass must be
    # impossible (conn.execute("") and comment-only SQL do not raise in CPython).
    empty_gold_sql = "SELECT id FROM customers WHERE id = 999"
    empty_gold = rows_of(empty_gold_sql)
    report("12a-empty-gold-is-empty", empty_gold == (), f"(got={empty_gold})")
    expect("12b-empty-fence-refused", verify_item(DB, "```sql\n\n```", empty_gold), False, "extract:empty-sql")
    expect("12c-comment-only-fence", verify_item(DB, "```sql\n-- nope\n```", empty_gold), False)
    direct = execute_readonly(DB, "-- nope")
    report(
        "12d-comment-only-direct",
        not direct.passed and direct.reason in {"no-result-set", "multi-statement-or-empty"},
        f"(reason={direct.reason})",
    )
    # Non-finite floats normalize to deterministic text tokens; no OverflowError.
    report(
        "12e-inf-nan-normalize",
        normalize_value(float("inf")) == "inf"
        and normalize_value(float("-inf")) == "-inf"
        and normalize_value(float("nan")) == "nan",
    )
    big = execute_readonly(DB, "SELECT 1e309")
    report("12f-inf-query-no-crash", isinstance(big, Verdict), f"(passed={big.passed} reason={big.reason} rows={big.rows})")
    if big.passed:
        expect("12g-inf-self-consistent", verify_item(DB, fenced("SELECT 1e309"), big.rows), True)
    # Blobs are tagged and can never equal a TEXT value.
    report(
        "12h-blob-tagged",
        normalize_value(b"ABC") == ("blob", "414243")
        and normalize_value(b"ABC") != "414243"
        and normalize_value(("blob", "414243")) == ("blob", "414243")
        and normalize_value(["blob", "414243"]) == ("blob", "414243"),
    )
    blob_gold = "SELECT X'414243'"
    blob_rows = rows_of(blob_gold)
    # One row, one column, value = the tagged blob tuple. (The first draft of
    # this case missed one row-nesting level -- the verifier was right, the
    # test's expectation was wrong.)
    report("12i-blob-roundtrip", blob_rows == ((("blob", "414243"),),), f"(got={blob_rows})")
    expect("12j-blob-same-passes", verify_item(DB, fenced(blob_gold), blob_rows), True)
    expect("12k-blob-vs-text-fails", verify_item(DB, fenced("SELECT 'ABC'"), blob_rows), False, "multiset-mismatch")
    # Window-function, CTE-inner, and literal ORDER BY do not mark a gold query
    # as ranking ([OP] audit B3); outer-level ORDER BY still does.
    report("12l-window-not-ranking", gold_is_ranking("SELECT city, ROW_NUMBER() OVER (ORDER BY city) AS rn FROM customers") is False)
    report("12m-cte-inner-not-ranking", gold_is_ranking("WITH t AS (SELECT id FROM customers ORDER BY id DESC) SELECT id FROM t") is False)
    report("12n-outer-ranking", gold_is_ranking("SELECT id FROM customers ORDER BY id") is True)
    report("12o-literal-order-by-not-ranking", gold_is_ranking("SELECT 'a(b) ORDER BY c' AS s FROM customers") is False)


def case_column_permutation() -> None:
    """[OP] decision 3 (ood_real column-order amendment, design §17): ONE
    consistent column permutation across ALL rows may pass ood_real; per-row
    sorted-value comparison is banned (false positives); parametric bands stay
    positional (column_permutation defaults False everywhere)."""
    # Ordered gold: (city, id). Candidate projects (id, city) — the exact swap —
    # with the same ORDER BY: rows are consistently permuted, so it passes.
    gold = "SELECT city, id FROM customers ORDER BY city, id"
    gold_rows = rows_of(gold)
    swapped = "SELECT id, city FROM customers ORDER BY city, id"
    expect(
        "13a-ordered-consistent-perm-passes",
        verify_item(DB, fenced(swapped), gold_rows, gold_sql=gold, column_permutation=True),
        True,
    )
    # The same candidate under the locked default (parametric semantics) fails.
    expect(
        "13b-ordered-consistent-perm-fails-default-off",
        verify_item(DB, fenced(swapped), gold_rows, gold_sql=gold),
        False,
        "ordered-mismatch",
    )
    # [OP]'s false-positive control: row 0 swapped, row 1 not. Per-row sorted
    # comparison would pass this; the single-permutation rule must NOT.
    inconsistent_gold = (("DFW", 1), ("IAD", 3))
    inconsistent_cand = Verdict(True, "ok", ((1, "DFW"), (3, "IAD")))
    # ^ consistent swap -> passes
    expect_direct = compare_rows(inconsistent_gold, inconsistent_cand, ordered=True, column_permutation=True)
    report("13c-consistent-swap-passes", expect_direct.passed, f"(reason={expect_direct.reason})")
    mixed_gold = (("DFW", 1), ("IAD", 3))
    mixed_cand = Verdict(True, "ok", ((1, "DFW"), ("IAD", 3)))  # row0 swapped, row1 not
    mixed = compare_rows(mixed_gold, mixed_cand, ordered=True, column_permutation=True)
    report(
        "13d-inconsistent-per-row-fails",
        not mixed.passed and mixed.reason == "ordered-mismatch",
        f"(passed={mixed.passed} reason={mixed.reason})",
    )
    # Multiset mode: row order free AND one consistent column permutation.
    # (gold[0] must be reachable from SOME candidate row under π — the derivation
    # pairs gold[0] with each candidate row.)
    ms_gold = (("SHIPPED", 10), ("PENDING", 5))
    ms_cand = Verdict(True, "ok", ((10, "SHIPPED"), (5, "PENDING")))
    ms = compare_rows(ms_gold, ms_cand, ordered=False, column_permutation=True)
    report("13e-multiset-perm-passes", ms.passed, f"(reason={ms.reason})")
    ms_default = compare_rows(ms_gold, ms_cand, ordered=False)
    report(
        "13f-multiset-perm-fails-default-off",
        not ms_default.passed and ms_default.reason == "multiset-mismatch",
        f"(reason={ms_default.reason})",
    )
    # Multiset with reordered rows + consistent swap: rows shuffled AND columns
    # swapped — both flexibilities at once.
    ms2_gold = (("SHIPPED", 10), ("PENDING", 5), ("SHIPPED", 20))
    ms2_cand = Verdict(True, "ok", ((5, "PENDING"), (20, "SHIPPED"), (10, "SHIPPED")))
    ms2 = compare_rows(ms2_gold, ms2_cand, ordered=False, column_permutation=True)
    report("13e3-multiset-shuffled-perm-passes", ms2.passed, f"(reason={ms2.reason})")
    # Column-count mismatch can never be fixed by a permutation.
    n_gold = (("a", 1),)
    n_cand = Verdict(True, "ok", ((1, "a", "x"),))
    n = compare_rows(n_gold, n_cand, ordered=False, column_permutation=True)
    report(
        "13g-column-count-mismatch-fails",
        not n.passed and n.reason == "multiset-mismatch",
        f"(reason={n.reason})",
    )
    # Duplicate-value row: multiple permutations derive, at least one must work
    # (gold ('a','a') vs candidate ('a','a') trivially; and ('b','a') vs ('a','b')).
    dup_gold = (("a", "a"), ("b", "c"))
    dup_cand = Verdict(True, "ok", (("a", "a"), ("c", "b")))
    dup = compare_rows(dup_gold, dup_cand, ordered=False, column_permutation=True)
    report("13e2-dup-values-multiset-perm-passes", dup.passed, f"(reason={dup.reason})")


def main() -> int:
    report("normalize-sanity", normalize_value(5.0) == 5 and normalize_value(None) is None)
    report("reward-mapping", reward(Verdict(True, "pass")) == 1.0 and reward(Verdict(False, "x")) == 0.0)
    report("row-cap-constant", ROW_CAP == 10_000, f"(ROW_CAP={ROW_CAP})")
    case_whitelist()
    case_happy_path()
    case_alias_insensitive()
    case_multiset_unordered()
    case_ordered_ranking()
    case_int_float_and_rounding()
    case_null_distinct()
    case_extraction()
    case_safety()
    case_caps_and_budget()
    case_recursive_cte_allowed()
    case_determinism()
    case_audit_fixes()
    case_column_permutation()
    total = len(FAILURES)
    print(f"SUMMARY failures={total}" + (f" cases={FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
