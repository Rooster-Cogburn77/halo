"""Unit tests for merge_parity_export.py pure functions ([OP] packet item 3; Stage-4 small-shard export, Dec 7).

The heavy imports (torch/transformers/peft) live inside main(), so these pure functions import cleanly in the halo
venv. Standalone (lane convention):
    py ft_meta/pipeline/test_merge_parity_units.py
Exit 0 = all pass, 1 = any failure. Deterministic output.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path

from merge_parity_export import (
    config_differences,
    index_lists_every_shard,
    is_allowed_export_file,
    is_base_aux_file,
    max_abs_diff,
    parity_messages,
    parity_verdict,
    pick_parity_rows,
    row_length_chars,
    select_base_aux_files,
    sha256_file,
    shard_report,
    stray_export_files,
    summarize_diffs,
)

FAILURES: list[str] = []

# The base repo meta-models/Muse-Glimmer-30B at 1297fd7d as the Hub listed it on Dec 7 (14 files).
BASE_REPO_FILES = [
    ".eval_results/mmi.yaml",
    ".gitattributes",
    "LICENSE",
    "README.md",
    "USAGE_POLICY.md",
    "chat_template.jinja",
    "config.json",
    "generation_config.json",
    "model-00001-of-00002.safetensors",
    "model-00002-of-00002.safetensors",
    "model.safetensors.index.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
# What the train image's snapshot_download(allow_patterns=...) returned for the base (probed Dec 7 in hopper-1.3.0).
BASE_SNAPSHOT_FILES = ["LICENSE", "chat_template.jinja", "config.json", "generation_config.json", "model.safetensors.index.json", "processor_config.json", "tokenizer.json", "tokenizer_config.json"]
# What the cache's snapshot directory held in job 6b176d16ee3e16bc21b3e57e when the export listed it: those eight AND
# the two weight shards the model load had already put there. The first version copied the shards (59.55 GB).
FAILED_JOB_CACHE_LISTING = BASE_SNAPSHOT_FILES + ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def test_max_abs_diff() -> None:
    report("diff_identical", max_abs_diff([[1.0, 2.0]], [[1.0, 2.0]]) == 0.0)
    report("diff_basic", abs(max_abs_diff([[1.0, 2.0, 3.0]], [[1.0, 2.0014, 2.9]]) - 0.1) < 1e-12)
    report(
        "diff_symmetry",
        max_abs_diff([[0.0, -5.0]], [[0.0, 5.0]]) == 10.0
        and max_abs_diff([[1.0, 2.0]], [[3.0, 2.0]]) == max_abs_diff([[3.0, 2.0]], [[1.0, 2.0]]) == 2.0,
    )
    for name, a, b in (("diff_width_mismatch_raises", [[1.0]], [[1.0, 2.0]]), ("diff_count_mismatch_raises", [[1.0]], [])):
        try:
            max_abs_diff(a, b)
            report(name, False)
        except ValueError:
            report(name, True)


def test_parity_verdict() -> None:
    v = parity_verdict([0.0, 0.001, 0.0014], 0.0014)
    report("verdict_all_within", v["pass"] is True and v["reason"] == "ok" and v["rows"] == 3, f"({v})")
    v = parity_verdict([0.0, 0.0015], 0.0014)
    report("verdict_one_over", v["pass"] is False and v["rows_over_tolerance"] == 1)
    v = parity_verdict([], 0.0014)
    report("verdict_empty_fails", v["pass"] is False and v["reason"] == "no parity rows")
    report("verdict_boundary_is_within", parity_verdict([0.0014], 0.0014)["pass"] is True)  # <= tolerance passes
    report("verdict_just_over_fails", parity_verdict([0.00139999, 0.00140001], 0.0014)["pass"] is False)


def test_summarize() -> None:
    s = summarize_diffs([0.1, 0.3, 0.2])
    report("summarize_basic", s == {"n": 3, "max": 0.3, "p50": 0.2}, f"({s})")
    report("summarize_empty", summarize_diffs([]) == {"n": 0, "max": None, "p50": None})


def kit_row(prompt: str, reasoning: str | None, content: str) -> dict:
    assistant = {"role": "assistant", "reasoning_content": reasoning or "", "content": content}
    return {"prompt": [{"role": "user", "content": prompt}], "completions": [[assistant]], "rewards": [1.0]}


def test_parity_messages() -> None:
    m = parity_messages(kit_row("Find all books.", "Think about the schema.", "SELECT 1;"))
    ok = m == [{"role": "user", "content": "Find all books."}, {"role": "assistant", "content": "SELECT 1;", "reasoning_content": "Think about the schema."}]
    report("messages_from_a_kit_row", ok, f"({m})")
    m = parity_messages(kit_row("Q", None, "SELECT 2;"))
    report("messages_without_reasoning_carry_no_empty_key", m[1] == {"role": "assistant", "content": "SELECT 2;"})
    m = parity_messages({"prompt": "a plain string", "completions": ["SELECT 3;"]})
    report("messages_tolerate_plain_strings", m[0]["content"] == "a plain string" and m[1]["content"] == "SELECT 3;")
    report("row_length_sums_prompt_and_completion", row_length_chars(kit_row("abcd", "xyz", "SELECT 1;")) == 4 + 3 + 9)


def test_pick_parity_rows() -> None:
    rows = [kit_row("p" * (10 * i), None, "c" * (5 * i)) for i in range(1, 41)]  # lengths 15, 30, ... 600
    picks = pick_parity_rows(rows, 6)
    report("picks_are_deterministic", picks == pick_parity_rows(rows, 6), f"({picks})")
    report("picks_span_shortest_to_longest", len(picks) == 6 and picks[0] == 0 and picks[-1] == 39, f"({picks})")
    report("picks_are_sorted_by_length", picks == sorted(picks, key=lambda i: row_length_chars(rows[i])))
    # a token budget keeps the longest row and the short end, dropping the next-longest first
    picks = pick_parity_rows(rows, 6, token_budget=400, tokens_of=lambda i: row_length_chars(rows[i]) // 10 + 1)
    total = sum(row_length_chars(rows[i]) // 10 + 1 for i in picks)
    report("budget_keeps_the_longest_and_fits", picks[-1] == 39 and total <= 400 and len(picks) >= 2, f"({picks} tokens {total})")
    report("budget_that_fits_changes_nothing", pick_parity_rows(rows, 6, 10**9, lambda i: 1) == pick_parity_rows(rows, 6))
    # a budget no row fits leaves exactly one (the gate then refuses: fewer than 2 rows)
    report("impossible_budget_leaves_the_longest_only", pick_parity_rows(rows, 6, token_budget=1, tokens_of=lambda i: row_length_chars(rows[i]) // 10 + 1) == [39])
    report("one_pick_is_the_longest", pick_parity_rows(rows, 1) == [39])
    report("no_rows_no_picks", pick_parity_rows([], 6) == [])
    report("n_above_the_count_takes_every_row", len(pick_parity_rows(rows[:3], 6)) == 3)


def test_shard_report() -> None:
    g = 4_000_000_000
    sizes = {f"model-{i:05d}-of-00004.safetensors": g for i in range(1, 5)} | {"config.json": 100, "model.safetensors.index.json": 200}
    r = shard_report(sizes, 5_368_709_120)
    report("four_small_shards_pass", r["pass"] and r["shards"] == 4 and r["bytes"] == 4 * g and r["numbering_complete"], f"({r})")
    big = dict(sizes)
    big["model-00002-of-00004.safetensors"] = 5_368_709_121
    r = shard_report(big, 5_368_709_120)
    report("a_shard_one_byte_over_fails_and_is_named", not r["pass"] and r["over_limit"] == ["model-00002-of-00004.safetensors"] and r["largest_bytes"] == 5_368_709_121, f"({r})")
    r = shard_report({"model-00001-of-00002.safetensors": g, "model-00002-of-00003.safetensors": g}, 5_368_709_120)
    report("mixed_totals_fail", not r["pass"] and not r["numbering_complete"])
    r = shard_report({"model-00002-of-00002.safetensors": g}, 5_368_709_120)
    report("a_missing_shard_fails", not r["pass"] and not r["numbering_complete"])
    r = shard_report({"config.json": 10}, 5_368_709_120)
    report("no_shards_fail", not r["pass"] and r["shards"] == 0 and r["largest_bytes"] == 0)
    r = shard_report({"model-00001-of-00001.safetensors": 5_368_709_120}, 5_368_709_120)
    report("a_shard_exactly_at_the_limit_passes", r["pass"], "(<= limit passes)")
    r = shard_report({"model.safetensors": 1000, "config.json": 10}, 5_368_709_120)
    report("a_single_unsplit_file_is_one_shard", r["pass"] and r["shards"] == 1 and r["numbering_complete"] and r["largest_bytes"] == 1000, f"({r})")
    r = shard_report({"model.safetensors": 2000, "model-00001-of-00002.safetensors": 10}, 5_368_709_120)
    report("a_single_file_beside_numbered_shards_fails", not r["pass"] and r["shards"] == 2)


def test_index() -> None:
    report("index_listing_every_shard_passes", index_lists_every_shard(True, ["model-00002-of-00002.safetensors", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]))
    report("index_missing_a_shard_fails", not index_lists_every_shard(True, ["model-00001-of-00002.safetensors"], ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]))
    report("index_naming_another_file_fails", not index_lists_every_shard(True, ["model-00001-of-00003.safetensors"], ["model-00001-of-00002.safetensors"]))
    report("one_shard_needs_no_index", index_lists_every_shard(False, [], ["model.safetensors"]))
    report("two_shards_without_an_index_fail", not index_lists_every_shard(False, [], ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]))


def test_export_file_sets() -> None:
    allowed = ["LICENSE", "chat_template.jinja", "config.json", "generation_config.json", "model-00001-of-00015.safetensors", "model.safetensors.index.json", "model.safetensors", "preprocessor_config.json", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"]
    report("every_export_file_is_allowed", all(is_allowed_export_file(n) for n in allowed), str([n for n in allowed if not is_allowed_export_file(n)]))
    report("a_clean_export_has_no_strays", stray_export_files(allowed) == [])
    sidecars = ["README.md", "USAGE_POLICY.md", "trainer_state.json", "scheduler.pt", "optimizer.pt", "training_args.bin", "adapter_config.json", "adapter_model.safetensors", "resume_adapter.json", "rng_state_0.pth", "model-streaming-00001", "trainer.log", "sub/config.json", "model.safetensors.index.json.bak", ".gitattributes"]
    report("every_sidecar_and_anything_else_is_a_stray", stray_export_files(sidecars) == sorted(sidecars), f"({stray_export_files(sidecars)}")
    mixed = stray_export_files(allowed + ["README.md", "scheduler.pt"])
    report("strays_are_reported_sorted", mixed == ["README.md", "scheduler.pt"])
    aux = sorted(n for n in BASE_REPO_FILES if is_base_aux_file(n))
    report("base_aux_filter_selects_exactly_what_the_hub_snapshot_did", aux == sorted(BASE_SNAPSHOT_FILES), f"({aux})")
    report("base_aux_filter_takes_no_weights_no_card_nothing_nested", not any(is_base_aux_file(n) for n in ("model-00001-of-00002.safetensors", "model.safetensors", "README.md", "USAGE_POLICY.md", ".gitattributes", ".eval_results/mmi.yaml", "LICENSES/other.txt")))
    report("base_aux_filter_is_case_sensitive", is_base_aux_file("LICENSE") and not is_base_aux_file("license"))
    got = select_base_aux_files(FAILED_JOB_CACHE_LISTING)
    report("select_never_takes_the_cached_weight_shards", got == sorted(BASE_SNAPSHOT_FILES), f"({got})")
    report("select_from_the_base_repo_is_the_eight", select_base_aux_files(BASE_REPO_FILES) == sorted(BASE_SNAPSHOT_FILES))
    report("select_is_sorted_and_ignores_nested", select_base_aux_files(["tokenizer.json", "LICENSE", "kit/model.safetensors", "README.md", "model.safetensors"]) == ["LICENSE", "tokenizer.json"])
    report("select_of_nothing_is_nothing", select_base_aux_files([]) == [])


def test_config_differences() -> None:
    d = config_differences({"a": 1, "b": [1, 2], "c": "x"}, {"a": 1, "b": [1, 2], "d": "y"})
    report("config_differences_reports_changed_added_and_absent", d == {"c": {"base": "x", "export": "<absent>"}, "d": {"base": "<absent>", "export": "y"}}, f"({d})")
    report("config_differences_none_when_equal", config_differences({"a": {"b": 1}}, {"a": {"b": 1}}) == {})
    d = config_differences({"a": {"b": 1, "c": 2, "d": {"e": 1}}, "t": [1, 2]}, {"a": {"b": 1, "c": 3, "d": 1}, "t": [1, 2]})
    report("config_differences_goes_down_to_dotted_leaves", d == {"a.c": {"base": 2, "export": 3}, "a.d": {"base": {"e": 1}, "export": 1}}, f"({d})")


def test_sha256_file() -> None:
    preferred = Path(os.environ.get("TEMP", ".")) / "opencode"
    tmp = Path(tempfile.mkdtemp(prefix="ft_meta_merge_units_", dir=preferred if preferred.is_dir() else None))
    try:
        blob = bytes(range(256)) * 1000
        (tmp / "w.bin").write_bytes(blob)
        report("sha256_matches_hashlib", sha256_file(tmp / "w.bin") == hashlib.sha256(blob).hexdigest())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    test_max_abs_diff()
    test_parity_verdict()
    test_summarize()
    test_parity_messages()
    test_pick_parity_rows()
    test_shard_report()
    test_index()
    test_export_file_sets()
    test_config_differences()
    test_sha256_file()
    total = len(FAILURES)
    print(f"SUMMARY failures={total}" + (f" tests={FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
