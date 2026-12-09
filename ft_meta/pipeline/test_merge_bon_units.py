"""Unit tests for pipeline/merge_bon_sets.py (standalone, no pytest; numpy needed for the split replica).

    py ft_meta/pipeline/test_merge_bon_units.py
Exit 0 = all pass, 1 = any failure. Deterministic output.

The split numbers pinned here were OBSERVED in the training image (public.ecr.aws/whitecircle/halo:hopper-1.3.0,
datasets 5.0.1) by running the library's own `train_test_split(test_size, seed=42)` — the call the kit makes —
not derived from a reading of its source.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import merge_bon_sets as m  # noqa: E402

FAILURES: list[str] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def group(item_id: str, passes: int, db: str = "db_a") -> dict:
    rewards = [1.0] * passes + [0.0] * (8 - passes)
    return {
        "prompt": [{"role": "user", "content": f"Question for {item_id}?"}],
        "completions": [[{"role": "assistant", "reasoning_content": f"plan {item_id} {i}", "content": f"SELECT {i};"}] for i in range(8)],
        "rewards": rewards,
        "item_id": item_id,
        "suite": "bird_train",
        "band": "moderate",
        "subfamily": "x",
        "db_id": db,
        "db_sha256": "0" * 64,
        "passes": passes,
        "n_samples": 8,
    }


def prov(row: dict, tokens: int = 100) -> dict:
    return {
        "item_id": row["item_id"],
        "rewards": list(row["rewards"]),
        "samples": [{"finish_reason": "stop", "reasoning_chars": 10, "content_chars": 9, "completion_tokens": tokens + i, "mean_nll": 0.3, "error": None} for i in range(8)],
    }


def make_set(root: Path, name: str, rows: list[dict]) -> Path:
    folder = root / name
    (folder / "data" / "stage3").mkdir(parents=True)
    (folder / "results" / f"stage2_bon_{name}").mkdir(parents=True)
    dataset = folder / "data" / "stage3" / f"offline_grpo_mixed_{name}.jsonl"
    dataset.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    dataset.with_name(dataset.stem + ".provenance.jsonl").write_text("".join(json.dumps(prov(r)) + "\n" for r in rows), encoding="utf-8", newline="\n")
    (folder / "results" / f"stage2_bon_{name}" / "bon_report.json").write_text(json.dumps({"n_items": 400, "n_mixed_groups": len(rows), "yield_pct": 17.5}), encoding="utf-8")
    return folder


def run_main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = m.main(argv)
    return rc, out.getvalue(), err.getvalue()


def test_row_problem() -> None:
    good = group("a1", 4)
    report("row_problem_accepts_the_contract", m.row_problem(good, prov(good)) is None)
    cases = {}
    r = copy.deepcopy(good)
    r["prompt"] = "a plain string"
    cases["prompt_not_a_list"] = r
    r = copy.deepcopy(good)
    r["completions"] = r["completions"][:7]
    cases["seven_completions"] = r
    r = copy.deepcopy(good)
    r["rewards"][0] = 0.5
    cases["non_binary_reward"] = r
    r = copy.deepcopy(good)
    r["rewards"] = [1.0] * 8
    cases["all_pass"] = r
    r = copy.deepcopy(good)
    r["rewards"] = [0.0] * 8
    cases["all_fail"] = r
    r = copy.deepcopy(good)
    r["passes"] = 3
    cases["passes_disagree"] = r
    r = copy.deepcopy(good)
    r["completions"][2] = [{"role": "assistant", "reasoning_content": "x", "content": "   "}]
    cases["blank_completion"] = r
    r = copy.deepcopy(good)
    r.pop("item_id")
    cases["no_item_id"] = (r, None)  # no id to build a sidecar row for; the sidecar checks are skipped
    r = copy.deepcopy(good)
    r["rewards"] = [True] * 4 + [0.0] * 4
    cases["bool_reward"] = r
    bad_prov = prov(good)
    bad_prov["item_id"] = "zzz"
    cases["provenance_other_item"] = (good, bad_prov)
    bad_prov = prov(good)
    bad_prov["rewards"] = [1.0] * 8
    cases["provenance_rewards_differ"] = (good, bad_prov)
    refused = {k: m.row_problem(*(v if isinstance(v, tuple) else (v, prov(v)))) is not None for k, v in cases.items()}
    report("row_problem_refuses_each_defect", all(refused.values()), f"(accepted={[k for k, v in refused.items() if not v]})")


def test_merge() -> None:
    s1 = {"name": "set1", "rows": [group("c", 3), group("a", 5)], "prov": [prov(group("c", 3)), prov(group("a", 5))]}
    s2 = {"name": "set2", "rows": [group("b", 2)], "prov": [prov(group("b", 2))]}
    rows, provs, origins = m.merge([s1, s2])
    report("merge_sorts_by_item_id_and_keeps_sources", [r["item_id"] for r in rows] == ["a", "b", "c"] and [p["item_id"] for p in provs] == ["a", "b", "c"] and origins == ["set1", "set2", "set1"])
    s_dup = {"name": "set2", "rows": [group("a", 1)], "prov": [prov(group("a", 1))]}
    try:
        m.merge([s1, s_dup])
        caught = ""
    except m.MergeError as exc:
        caught = exc.problems[0]["reason"]
    report("merge_refuses_an_item_in_two_sets", "already in set" in caught, f"(reason={caught!r})")
    bad = group("d", 4)
    bad["rewards"][1] = 7.0
    try:
        m.merge([{"name": "set1", "rows": [bad], "prov": [prov(bad)]}])
        why = ""
    except m.MergeError as exc:
        why = exc.problems[0]["reason"]
    report("merge_reports_every_contract_failure", "strict" in why, f"(reason={why!r})")


# Observed in the training image: groups -> {test_size: held-out count}
IMAGE_TABLE = {
    100: {0.05: 5, 0.08: 8, 0.1: 10},
    137: {0.05: 7, 0.08: 11, 0.1: 14},
    140: {0.05: 7, 0.08: 12, 0.1: 14},
    149: {0.05: 8, 0.08: 12, 0.1: 15},
    150: {0.05: 8, 0.08: 12, 0.1: 15},
    151: {0.05: 8, 0.08: 13, 0.1: 16},
    152: {0.05: 8, 0.08: 13, 0.1: 16},
}
IMAGE_IDS_150_AT_008 = ["i0003", "i0004", "i0033", "i0070", "i0079", "i0081", "i0105", "i0120", "i0123", "i0124", "i0130", "i0134"]


def test_split() -> None:
    bad = [(g, ts) for g, row in IMAGE_TABLE.items() for ts, n in row.items() if m.held_out_count(g, ts) != n]
    report("held_out_count_matches_the_training_image", not bad, f"(cases={sum(len(r) for r in IMAGE_TABLE.values())} mismatches={bad})")
    ids = [f"i{n:04d}" for n in range(150)]
    plan = m.split_plan(150, 0.08, ids, epochs=2)
    report("split_plan_reproduces_the_image_ids", plan["held_out_item_ids"] == IMAGE_IDS_150_AT_008, f"(got={plan['held_out_item_ids']})")
    ok = (
        plan["eval_groups"] == 12
        and plan["train_groups"] == 138
        and plan["train_rows"] == 1104
        and plan["partial_last_step_rows_per_epoch"] == 0
        and plan["steps_per_epoch"] == 69
        and plan["total_steps"] == 138
        and plan["save_steps"] == plan["eval_steps"] == 69
        and plan["checkpoints_expected"] == [69, 138]
    )
    report("split_plan_step_numbers_150_groups", ok, f"(steps/epoch={plan['steps_per_epoch']} total={plan['total_steps']})")
    odd = m.split_plan(149, 0.05, [f"i{n:04d}" for n in range(149)], epochs=2)  # 8 held out -> 141 train groups
    report("odd_train_groups_end_each_epoch_on_a_half_step", odd["train_groups"] == 141 and odd["partial_last_step_rows_per_epoch"] == 8 and odd["steps_per_epoch"] == 71 and odd["total_steps"] == 142, f"(plan={odd['train_groups']} -> {odd['steps_per_epoch']})")
    results = {}
    for g in (130, 140, 145, 150, 151, 152, 160):
        ts, note = m.choose_test_size(g)
        plan = m.split_plan(g, ts, [f"i{n:04d}" for n in range(g)], epochs=2)
        results[g] = (ts, plan["eval_groups"], plan["train_groups"])
    ok = all(10 <= e <= 15 and t % 2 == 0 for _ts, e, t in results.values())
    report("choose_test_size_holds_out_10_to_15_with_an_even_train_count", ok, f"({results})")
    report("choose_test_size_prefers_12_at_its_natural_proportion", results[150][:2] == (0.08, 12) and results[140][:2] == (0.085, 12), f"(150 -> {results[150]}, 140 -> {results[140]})")
    refused = False
    try:
        m.split_plan(3, 0.5, ["a", "a", "b"], epochs=2)
    except ValueError:
        refused = True
    report("split_plan_refuses_duplicate_ids", refused)


def test_main(tmp: Path) -> None:
    s1 = make_set(tmp, "set1", [group("c", 3), group("a", 5), group("e", 1)])
    s2 = make_set(tmp, "set2", [group("b", 2), group("d", 6), group("f", 4), group("g", 7)])
    out = tmp / "merged"
    rc, stdout, stderr = run_main(["--set", f"set1={s1}", "--set", f"set2={s2}", "--job-id", "set1=job1", "--out", str(out), "--test-size", "0.3"])
    dataset = out / "offline_grpo_mixed_merged.jsonl"
    rows = [json.loads(l) for l in dataset.read_text(encoding="utf-8").splitlines() if l.strip()] if dataset.is_file() else []
    manifest = json.loads((out / "offline_grpo_mixed_merged.MANIFEST.json").read_text(encoding="utf-8")) if (out / "offline_grpo_mixed_merged.MANIFEST.json").is_file() else {}
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest() if dataset.is_file() else None
    ok = (
        rc == 0
        and [r["item_id"] for r in rows] == list("abcdefg")
        and manifest.get("groups_by_set") == {"set1": 3, "set2": 4}
        and manifest["output"]["sha256"] == digest
        and manifest["output"]["rows"] == 7
        and [i["job_id"] for i in manifest["inputs"]] == ["job1", None]
        and [i["sha256"] for i in manifest["inputs"]] == [hashlib.sha256((s1 / "data/stage3/offline_grpo_mixed_set1.jsonl").read_bytes()).hexdigest(), hashlib.sha256((s2 / "data/stage3/offline_grpo_mixed_set2.jsonl").read_bytes()).hexdigest()]
        and manifest["split_plan"]["eval_groups"] == 3  # ceil(0.3 * 7)
        and manifest["split_plan"]["steps_per_epoch"] == 2  # 4 train groups = 32 rows / 16
        and manifest["completion_tokens"]["max"] == 107
        and dataset.read_bytes().count(b"\r") == 0
    )
    report("main_merges_two_sets_and_writes_a_true_manifest", ok, f"(rc={rc} rows={len(rows)} by_set={manifest.get('groups_by_set')})")
    dup = tmp / "merged_dup"
    rc, _o, err = run_main(["--set", f"set1={s1}", "--set", f"set2={make_set(tmp, 'set2b', [group('a', 2)])}", "--out", str(dup)])
    report("main_refuses_an_overlap_and_writes_nothing", rc == 4 and not dup.exists() and "already in set" in err, f"(rc={rc} written={dup.exists()})")
    broken = tmp / "broken"
    broken.mkdir()
    (broken / "offline_grpo_mixed_x.jsonl").write_text(json.dumps(group("z", 8)) + "\n", encoding="utf-8")
    (broken / "offline_grpo_mixed_x.provenance.jsonl").write_text(json.dumps(prov(group("z", 8))) + "\n", encoding="utf-8")
    rc, _o, err = run_main(["--set", f"bad={broken}", "--out", str(tmp / "never")])
    report("main_refuses_a_bad_row_and_writes_nothing", rc == 3 and not (tmp / "never").exists() and "ROW PROBLEM" in err, f"(rc={rc})")
    rc, _o, err = run_main(["--set", f"gone={tmp / 'no_such_dir'}", "--out", str(tmp / "never2")])
    report("main_refuses_a_missing_set", rc == 3 and "SET PROBLEM" in err, f"(rc={rc})")


def main() -> int:
    preferred = Path(os.environ.get("TEMP", ".")) / "opencode"  # os, not sys: this workstation's Python 3.14.2 has no sys.environ
    tmp = Path(tempfile.mkdtemp(prefix="ft_meta_merge_units_", dir=preferred if preferred.is_dir() else None))
    try:
        test_row_problem()
        test_merge()
        test_split()
        test_main(tmp)
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    print(f"SUMMARY failures={len(FAILURES)}" + (f" {FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
