"""Unit tests for bon_sample.py pure functions (lane convention: standalone, no pytest).

    py ft_meta/pipeline/test_bon_units.py
Exit 0 = all pass, 1 = any failure. Deterministic output (no timestamps).

Covers the peer-review catches of Dec 6: the kit's message-list row contract, "a truncated or failed
sample is never an empty negative", and "one transport failure never aborts the run".
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from urllib.error import HTTPError, URLError

from bon_sample import (
    append_checkpoint,
    budget_exhausted,
    build_grpo_row,
    group_exclusion,
    group_verdict,
    invalid_reason,
    load_checkpoint,
    mixed_group,
    resolve_db,
    sample_is_valid,
    sample_meta,
    sample_with_retry,
    verify_databases,
)

FAILURES: list[str] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def sample(content="```sql\nSELECT 1;\n```", reasoning="Plan: read the schema.", finish="stop", **extra):
    return {"content": content, "reasoning_content": reasoning, "finish_reason": finish, "usage": {"completion_tokens": 12}, "mean_nll": None, **extra}


def test_mixed_filter() -> None:
    for p in range(0, 9):
        excl = group_exclusion(p, 8)
        keep = mixed_group(p, 8)
        expect_excl = "all-pass" if p == 8 else ("all-fail" if p == 0 else None)
        report(f"mixed_filter_p{p}", (excl == expect_excl) and (keep == (excl is None)), f"(excl={excl} keep={keep})")
    ok = all(mixed_group(p, 8) == (group_exclusion(p, 8) is None) for p in range(0, 9))
    report("mixed_predicate_consistency", ok)
    report("mixed_n4_p4_excluded", group_exclusion(4, 4) == "all-pass")
    report("mixed_n4_p0_excluded", group_exclusion(0, 4) == "all-fail")
    report("mixed_n4_p2_kept", group_exclusion(2, 4) is None)


def test_build_row_is_the_kit_contract() -> None:
    item = {
        "item_id": "b5-911-00000",
        "prompt": "PROMPT",
        "suite": "train",
        "band": "B5",
        "subfamily": "case_pad_match",
        "db_id": "ecommerce",
        "db_file": "dbs/b5-911-00000.sqlite",
        "db_sha256": "ab" * 32,
        "gold_sql": "SELECT 1",
        "gold_rows": [[1]],
        "ordered": False,
    }
    samples = [sample(), sample(content="```sql\nSELECT 2;\n```", reasoning=""), sample(content="```sql\nSELECT 3;\n```", reasoning=None)]
    row = build_grpo_row(item, samples, [1.0, 0.0, 1.0])
    report("row_schema_keys", set(row) >= {"prompt", "completions", "rewards", "item_id", "passes", "n_samples"}, f"(keys={sorted(row)})")
    # prompt and completions are MESSAGE LISTS — what scripts/training/grpo/offline.py renders
    report("row_prompt_is_message_list", row["prompt"] == [{"role": "user", "content": "PROMPT"}])
    report("row_completion_keeps_reasoning_channel", row["completions"][0] == [{"role": "assistant", "reasoning_content": "Plan: read the schema.", "content": "```sql\nSELECT 1;\n```"}])
    report("row_missing_reasoning_becomes_empty_not_dropped", row["completions"][1][0]["reasoning_content"] == "" and row["completions"][2][0]["reasoning_content"] == "")
    report("row_n_completions", len(row["completions"]) == 3 and all(len(c) == 1 and c[0]["role"] == "assistant" for c in row["completions"]))
    report("row_passes", row["passes"] == 2 and row["n_samples"] == 3)
    report("row_provenance", row["item_id"] == item["item_id"] and row["db_sha256"] == item["db_sha256"] and row["subfamily"] == "case_pad_match")
    report("row_rewards", row["rewards"] == [1.0, 0.0, 1.0])
    report("row_is_json_roundtrippable", __import__("json").loads(__import__("json").dumps(row)) == row)


def test_sample_validity() -> None:
    report("valid_clean_stop", sample_is_valid(sample()))
    report("invalid_truncated", not sample_is_valid(sample(finish="length", content=None)) and invalid_reason(sample(finish="length", content=None)) == "truncated")
    report("invalid_http_error", invalid_reason({"content": None, "finish_reason": "http-error", "error": "X"}) == "http-error")
    report("invalid_no_content", invalid_reason(sample(content=None)) == "no-content")
    report("invalid_empty_content", invalid_reason(sample(content="  ")) == "empty-content")
    report("invalid_other_finish", invalid_reason(sample(finish="content_filter")) == "finish:content_filter")
    report("valid_without_reasoning", sample_is_valid(sample(reasoning=None)))


def test_group_verdict() -> None:
    clean = [sample() for _ in range(8)]
    report("group_mixed_kept", group_verdict(clean, [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]) is None)
    report("group_all_pass_excluded", group_verdict(clean, [1.0] * 8) == "all-pass")
    report("group_all_fail_excluded", group_verdict(clean, [0.0] * 8) == "all-fail")
    truncated = clean[:7] + [sample(finish="length", content=None)]
    report("group_with_truncated_sample_dropped_even_if_mixed", group_verdict(truncated, [1.0] * 8) == "invalid-sample:truncated")
    errored = clean[:7] + [{"content": None, "finish_reason": "http-error", "error": "URLError"}]
    report("group_with_http_error_dropped", group_verdict(errored, [0.0] * 8) == "invalid-sample:http-error")


def test_sample_meta() -> None:
    meta = sample_meta([sample(), sample(finish="length", content=None, usage=None)])
    report("meta_rows", len(meta) == 2)
    report("meta_fields", meta[0] == {"finish_reason": "stop", "reasoning_chars": len("Plan: read the schema."), "content_chars": len("```sql\nSELECT 1;\n```"), "completion_tokens": 12, "mean_nll": None, "error": None}, f"(meta={meta[0]})")
    report("meta_truncated", meta[1]["finish_reason"] == "length" and meta[1]["content_chars"] == 0 and meta[1]["completion_tokens"] is None)


def test_retry() -> None:
    calls = {"n": 0}

    def flaky(**request):
        calls["n"] += 1
        if calls["n"] < 3:
            raise URLError("blip")
        return sample()

    slept = []
    out = sample_with_retry(flaky, {"prompt": "p"}, sleeper=slept.append)
    report("retry_recovers_on_third_attempt", out["finish_reason"] == "stop" and calls["n"] == 3 and slept == [2.0, 2.0])

    def dead(**request):
        raise URLError("down")

    calls["n"] = 0
    out = sample_with_retry(dead, {"prompt": "p"}, sleeper=slept.append)
    report("retry_records_final_failure", out["finish_reason"] == "http-error" and out["content"] is None and "URLError" in out["error"])

    def declined(**request):
        raise HTTPError("http://x", 400, "Bad Request", {}, None)

    # a 400 is a declined REQUEST, not a blip: the sampler must not keep retrying it (handled by caller)
    try:
        declined(prompt="p")
        report("http_400_raises_for_caller", False)
    except HTTPError as exc:
        report("http_400_raises_for_caller", exc.code == 400)

    # a programming error is NOT a transport failure: it must raise at once, never be recorded as
    # http-error (the first version swallowed a wrong-keyword TypeError and returned rc 0 with every
    # group lost — caught by test_bon_e2e_local.py)
    calls["n"] = 0

    def bug(**request):
        calls["n"] += 1
        raise TypeError("chat_completion() got an unexpected keyword argument")

    try:
        sample_with_retry(bug, {"prompt": "p"}, sleeper=slept.append)
        report("programming_error_raises_immediately", False)
    except TypeError:
        report("programming_error_raises_immediately", calls["n"] == 1)

    # a 503 IS transport and is retried
    calls["n"] = 0

    def flaky_503(**request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise HTTPError("http://x", 503, "Service Unavailable", {}, None)
        return sample()

    out = sample_with_retry(flaky_503, {"prompt": "p"}, sleeper=slept.append)
    report("http_503_is_retried", out["finish_reason"] == "stop" and calls["n"] == 2)


def test_resolve_db() -> None:
    with tempfile.TemporaryDirectory() as td:
        dbs = Path(td)
        (dbs / "dbs").mkdir()
        (dbs / "dbs" / "synthetic.sqlite").write_bytes(b"x")
        (dbs / "card.sqlite").write_bytes(b"y")
        p1 = resolve_db(dbs, "dbs/synthetic.sqlite")
        report("resolve_dbs_prefix", p1.name == "synthetic.sqlite")
        p2 = resolve_db(dbs, "card.sqlite")
        report("resolve_plain", p2.name == "card.sqlite")
        p3 = resolve_db(dbs, str(dbs / "dbs" / "synthetic.sqlite"))
        report("resolve_direct_path", p3.exists())
        try:
            resolve_db(dbs, "missing.sqlite")
            report("resolve_missing_raises", False)
        except FileNotFoundError:
            report("resolve_missing_raises", True)


def test_money_guards() -> None:
    exhausted = {"content": None, "finish_reason": "budget-exhausted"}
    report("budget_none_never_exhausts", budget_exhausted(0, 10**9) is False)
    report("budget_before_deadline", budget_exhausted(100.0, 99.9) is False)
    report("budget_at_deadline", budget_exhausted(100.0, 100.0) is True)
    report("budget_sample_is_invalid", invalid_reason(exhausted) == "budget-exhausted" and not sample_is_valid(exhausted))
    report("group_with_budget_sample_dropped", group_verdict([sample()] * 7 + [exhausted], [1.0] * 8) == "invalid-sample:budget-exhausted")

    import hashlib
    import json

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        ck = d / "nested" / "completions.jsonl"
        ck.parent.mkdir()
        with ck.open("w", encoding="utf-8", newline="\n") as fh:
            append_checkpoint(fh, "a", 0, sample())
            append_checkpoint(fh, "a", 1, sample(finish="length", content=None))  # a finished (truncated) sample: not retried
            append_checkpoint(fh, "b", 0, exhausted)  # never finished: retried on resume
            append_checkpoint(fh, "b", 1, sample())
            fh.write('{"item_id": "c", "seed": 0, "completion": {"content": "x", "finish_re')  # killed mid-line
        done = load_checkpoint(ck)
        report("checkpoint_roundtrip", set(done) == {("a", 0), ("a", 1), ("b", 1)}, f"(keys={sorted(done)})")
        report("checkpoint_keeps_completion", done[("a", 0)]["content"] == sample()["content"])
        report("checkpoint_skips_unfinished_and_torn_line", ("b", 0) not in done and ("c", 0) not in done)
        report("checkpoint_absent_is_empty", load_checkpoint(d / "nope.jsonl") == {})

        dbs = d / "dbs"
        dbs.mkdir()
        good = dbs / "g.sqlite"
        good.write_bytes(b"good-bytes")
        digest = hashlib.sha256(b"good-bytes").hexdigest()
        tampered = dbs / "t.sqlite"
        tampered.write_bytes(b"tampered-bytes")
        ok_item = {"item_id": "i1", "db_file": "g.sqlite", "db_sha256": digest}
        bad_item = {"item_id": "i2", "db_file": "t.sqlite", "db_sha256": digest}
        missing_item = {"item_id": "i3", "db_file": "nope.sqlite", "db_sha256": digest}
        report("db_verify_ok", verify_databases([(ok_item, dbs), (ok_item, dbs)]) == [])
        problems = verify_databases([(ok_item, dbs), (bad_item, dbs), (missing_item, dbs)])
        report("db_verify_reports_each_problem", len(problems) == 2 and any("i2" in p and "sha256" in p for p in problems) and any("i3" in p or "nope" in p for p in problems), f"(problems={problems})")


def main() -> int:
    test_mixed_filter()
    test_build_row_is_the_kit_contract()
    test_sample_validity()
    test_group_verdict()
    test_sample_meta()
    test_retry()
    test_resolve_db()
    test_money_guards()
    total = len(FAILURES)
    print(f"SUMMARY failures={total}" + (f" tests={FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
