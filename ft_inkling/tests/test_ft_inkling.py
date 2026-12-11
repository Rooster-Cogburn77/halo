"""Unit checks for the ft-inkling task, its verifier and the evaluation CLI: $0, no model, no network.

python -m pytest ft_inkling/tests/test_ft_inkling.py -q      or      python ft_inkling/tests/test_ft_inkling.py
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from ft_inkling import adjudicate_v1 as task  # noqa: E402
from ft_inkling import eval_model_cli as cli  # noqa: E402
from ft_inkling import (  # noqa: E402
    reply_channels,
    stage_gate,
)

SPLITS = {name: task.generate_split(name, 42) for name in task.SIZES}


def prompt_text(case: dict) -> str:
    return " ".join(message["content"] for message in case["messages"])


class FakeEngine:
    """Answers with each case's canonical reply, or with a defect chosen per case id."""

    def __init__(self, defect=None):
        self.defect, self.calls = defect, []

    def prompts(self, cases):
        return [json.dumps(case["messages"]) for case in cases]

    def generate(self, prompts, *, seed, max_new_tokens):
        self.calls.append((len(prompts), seed, max_new_tokens))
        replies = []
        for prompt in prompts:
            case = {"messages": json.loads(prompt)}
            lookup = next(
                c
                for c in SPLITS["train"]
                + SPLITS["eval_seen"]
                + SPLITS["eval_ood"]
                + SPLITS["counterfactual"]
                + SPLITS["canary"]
                if c["messages"] == case["messages"]
            )
            reply = task.canonical_reply(lookup)
            if self.defect:
                reply = self.defect(lookup, reply)
            replies.append("  " + reply + "\nThank you.")
        return replies


class Task(unittest.TestCase):
    def test_oracle_is_exact_on_every_case(self):
        self.assertEqual(task.oracle_misses(42), [])
        self.assertEqual(task.oracle_misses(7), [])

    def test_generation_is_deterministic(self):
        for name in task.SIZES:
            again = task.generate_split(name, 42)
            self.assertEqual(
                [json.dumps(c, sort_keys=True) for c in again],
                [json.dumps(c, sort_keys=True) for c in SPLITS[name]],
                name,
            )

    def test_sizes_ids_and_families(self):
        for name, rows in SPLITS.items():
            self.assertEqual(len(rows), task.SIZES[name], name)
            self.assertEqual(len({c["id"] for c in rows}), len(rows), name)
        self.assertEqual(set(task.SPLITS["eval_ood"]), set(task.HELD_OUT))
        self.assertFalse(set(task.SPLITS["train"]) & set(task.HELD_OUT))

    def test_every_family_mixed_and_shortcuts_weak(self):
        for name in ("train", "eval_seen", "eval_ood"):
            rows = SPLITS[name]
            for family in {c["family"] for c in rows}:
                self.assertGreaterEqual(
                    len({c["answer"]["decision"] for c in rows if c["family"] == family}), 2, (name, family)
                )
            best_constant = Counter(json.dumps(c["answer"], sort_keys=True) for c in rows).most_common(1)[0][1]
            self.assertLessEqual(best_constant / len(rows), 0.15, name)
            first = 0
            for c in rows:
                rule = c["policy"]["rules"][0]
                first += task.score(
                    c,
                    task.canonical_reply(
                        dict(
                            c,
                            answer={
                                **c["answer"],
                                "decision": rule["then"],
                                "rule": rule["id"],
                                "facts": sorted(task.reads(rule["if"])),
                                "missing": [],
                            },
                        )
                    ),
                )["pass"]
            self.assertLessEqual(first / len(rows), 0.5, name)

    def test_no_prompt_or_rule_shared_between_training_and_any_evaluation(self):
        train_prompts = {prompt_text(c) for c in SPLITS["train"]}
        train_rules = {" ".join(task.phrase(r["if"]) for r in c["policy"]["rules"]) for c in SPLITS["train"]}
        for name in ("eval_seen", "eval_ood", "counterfactual"):
            self.assertFalse(train_prompts & {prompt_text(c) for c in SPLITS[name]}, name)
            self.assertFalse(
                train_rules & {" ".join(task.phrase(r["if"]) for r in c["policy"]["rules"]) for c in SPLITS[name]},
                name,
            )

    def test_counterfactual_twins_share_a_policy_and_differ_in_the_answer(self):
        rows = SPLITS["counterfactual"]
        self.assertEqual(len(rows), task.SIZES["counterfactual"])
        by_id = {c["id"]: c for c in rows}
        twins = [c for c in rows if c.get("twin_of")]
        self.assertEqual(len(twins), len(rows) // 2)
        for mate in twins:
            base = by_id[mate["twin_of"]]
            self.assertEqual(base["policy"], mate["policy"])
            keys = base["facts"].keys() | mate["facts"].keys()
            self.assertEqual(
                sum(base["facts"].get(key) != mate["facts"].get(key) for key in keys), 1
            )  # one fact changed, added or removed
            self.assertNotEqual(base["answer"], mate["answer"])

    def test_unknown_fact_is_named_and_decides_as_stated(self):
        for case in SPLITS["train"]:
            if case["family"] != "missing":
                continue
            (hidden,) = [name for name in task.HIDEABLE if name not in case["facts"]]
            answer = case["answer"]
            self.assertNotEqual(
                answer["decision"], "approve"
            )  # the unchecked deny rule never leaves an approve standing
            if answer[
                "missing"
            ]:  # named: the first unchecked rule in policy order that could have decided against an approve
                unchecked = next(
                    rule
                    for rule in case["policy"]["rules"]
                    if hidden in task.reads(rule["if"]) and rule["then"] != "approve"
                )
                self.assertEqual(
                    (answer["decision"], answer["rule"], answer["missing"]), ("escalate", unchecked["id"], [hidden])
                )
            else:  # a deny or a fired escalate decided first: final, and it names nothing missing
                self.assertIn(answer["decision"], ("deny", "escalate"))
                self.assertTrue(answer["rule"] != "default" or answer["decision"] == "deny")

    def test_solver_semantics(self):
        policy = {
            "name": "T",
            "default": "approve",
            "rules": [
                {"id": "R9", "if": ("ge", "amount", 100), "then": "approve", "order": 0},
                {"id": "R4", "if": ("ge", "amount", 50), "then": "deny", "order": 1},
                {"id": "R7", "if": ("eq", "region", "EU"), "then": "escalate", "order": 2},
            ],
        }
        case = {"policy": policy, "facts": {"amount": 120, "region": "EU"}}
        self.assertEqual(task.solve(case), {"decision": "deny", "rule": "R4", "facts": ["amount"], "missing": []})
        self.assertEqual(
            task.solve(dict(case, facts={"amount": 20, "region": "EU"})),
            {"decision": "escalate", "rule": "R7", "facts": ["region"], "missing": []},
        )
        self.assertEqual(
            task.solve(dict(case, facts={"amount": 20})),
            {"decision": "escalate", "rule": "R7", "facts": [], "missing": ["region"]},
        )
        self.assertEqual(
            task.solve(dict(case, facts={"amount": 20, "region": "US"})),
            {"decision": "approve", "rule": "default", "facts": [], "missing": []},
        )
        self.assertEqual(
            task.solve(dict(case, policy=dict(policy, default="deny"), facts={"amount": 20})),
            {"decision": "deny", "rule": "default", "facts": [], "missing": []},
        )
        # A fired approve is overturned by an unchecked deny or escalate rule, whichever comes first, never by an unchecked approve.
        lenient = {
            "name": "L",
            "default": "deny",
            "rules": [
                {"id": "R1", "if": ("ge", "amount", 10), "then": "approve", "order": 0},
                {"id": "R8", "if": ("eq", "kyc_level", "none"), "then": "approve", "order": 1},
                {"id": "R3", "if": ("eq", "channel", "web"), "then": "escalate", "order": 2},
                {"id": "R5", "if": ("eq", "verified", True), "then": "deny", "order": 3},
            ],
        }
        self.assertEqual(
            task.solve({"policy": lenient, "facts": {"amount": 50}}),
            {"decision": "escalate", "rule": "R3", "facts": [], "missing": ["channel"]},
        )
        self.assertEqual(
            task.solve({"policy": lenient, "facts": {"amount": 50, "channel": "app", "verified": False}}),
            {
                "decision": "approve",
                "rule": "R1",
                "facts": ["amount"],
                "missing": [],
            },  # an unchecked approve overturns nothing and names nothing
        )
        strict = dict(lenient, rules=[dict(rule, then="deny") for rule in lenient["rules"]])
        self.assertEqual(
            task.solve({"policy": strict, "facts": {"amount": 50}}),
            {"decision": "deny", "rule": "R1", "facts": ["amount"], "missing": []},
        )

    def test_verifier_is_strict(self):
        case = SPLITS["eval_seen"][0]
        good = task.canonical_reply(case)
        self.assertTrue(task.verify(case, good)["pass"])
        self.assertTrue(task.verify(case, "Let me think.\n" + good)["pass"])  # the reason line is free text

        def block(obj):
            return "<answer>" + json.dumps(obj) + "</answer>"

        answer = dict(case["answer"])
        for broken, reason in [
            (block(dict(answer, decision="escalate" if answer["decision"] != "escalate" else "deny")), "decision"),
            (block(dict(answer, rule="R1" if answer["rule"] != "R1" else "R2")), "rule"),
            (block(dict(answer, facts=answer["facts"] + ["region"])), "facts"),
            (block(dict(answer, missing=answer["missing"] + ["region"])), "missing"),
            (block(dict(answer, extra=1)), "keys"),
            (block(dict(answer, decision=answer["decision"].capitalize())), "decision"),
            (block(dict(answer, facts=answer["facts"] * 2 or ["region", "region"])), "keys"),
            (block([answer]), "format"),
            ("<answer>{not json}</answer>", "format"),
            (good.replace("</answer>", ""), "format"),
            (good + "\n" + good, "format"),
            ("approve", "format"),
        ]:
            self.assertEqual(task.verify(case, broken)["reason"], reason, broken[:60])
        other_order = block(dict(answer, facts=list(reversed(answer["facts"])), missing=[]))
        self.assertTrue(task.verify(case, other_order)["pass"])  # the lists are sets: order is free

    def test_canaries(self):
        for case in SPLITS["canary"]:
            self.assertTrue(task.score(case, case["answer"])["pass"])
            self.assertFalse(task.score(case, case["answer"] + "0")["pass"])


class Generation(unittest.TestCase):
    def test_cli_writes_every_split_with_a_manifest_and_refuses_a_broken_oracle(self):
        with tempfile.TemporaryDirectory() as td:
            out = pathlib.Path(td) / "data"
            self.assertEqual(task.main(["--out-dir", str(out), "--check"]), 0)
            manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
            for name, entry in manifest["files"].items():
                raw = (out / name).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"], name)
                self.assertEqual(raw.count(b"\n"), entry["rows"], name)
                self.assertNotIn(b"\r", raw, name)
            self.assertEqual(len((out / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()), 600)
            row = json.loads((out / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(row["messages"][-1]["role"], "assistant")
            self.assertIn("<answer>", row["messages"][-1]["content"])
            self.assertEqual(
                task.main(["--out-dir", str(out), "--seed", "43", "--check"]), 0
            )  # the oracle holds at another seed too


class StageGate(unittest.TestCase):
    """The between-stage gate: stage0's own summary, read before any trainer."""

    def summary(self, td: pathlib.Path, rate: float, capped: int, cases: int) -> pathlib.Path:
        path = td / "summary.json"
        path.write_text(
            json.dumps({"splits": {"eval_seen": {"rates": {"greedy": {"pass_rate": rate}},
                                                 "decode": {"by_mode": {"greedy": {"capped": capped, "n": cases}}}}}}),
            encoding="utf-8",
            newline="\n",
        )
        return path

    def test_the_gate_holds_the_bands_and_reads_the_numbers(self):
        with tempfile.TemporaryDirectory() as td:
            work = pathlib.Path(td)
            self.assertEqual(stage_gate.main(["--summary", str(self.summary(work, 0.8125, 1, 16))]), 0)  # smoke 3's low effort
            self.assertEqual(stage_gate.main(["--summary", str(self.summary(work, 0.62, 0, 76))]), 1)  # under the band
            self.assertEqual(stage_gate.main(["--summary", str(self.summary(work, 0.93, 0, 76))]), 1)  # over the band
            self.assertEqual(stage_gate.main(["--summary", str(self.summary(work, 0.82, 8, 76))]), 1)  # truncation 0.105 > 0.10
            self.assertEqual(stage_gate.main(["--summary", str(self.summary(work, 0.82, 7, 76))]), 0)  # truncation 0.092 <= 0.10
            self.assertEqual(stage_gate.main(["--summary", str(work / "absent.json")]), 1)  # no summary: no training


class Evaluation(unittest.TestCase):
    def run_fake(self, td: pathlib.Path, engine, seeds="7"):
        data = td / "data"
        task.main(["--out-dir", str(data)])
        saved, cli.load_engine = cli.load_engine, lambda spec: engine
        try:
            out = td / "eval" / type(engine).__name__
            code = cli.main(
                [
                    "run",
                    "--engine",
                    "fake:model",
                    "--data",
                    str(data),
                    "--splits",
                    "eval_seen,counterfactual,canary",
                    "--seeds",
                    seeds,
                    "--out-dir",
                    str(out),
                    "--batch-size",
                    "7",
                ]
            )
        finally:
            cli.load_engine = saved
        self.assertEqual(code, 0)
        return out

    def test_perfect_engine_scores_one_hundred_percent_and_is_normalized(self):
        with tempfile.TemporaryDirectory() as td:
            engine = FakeEngine()
            out = self.run_fake(pathlib.Path(td), engine)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            for split, rows in summary["splits"].items():
                self.assertEqual(rows["rates"]["greedy"]["pass_rate"], 1.0, split)
                self.assertEqual(rows["rates"]["sampled"]["pass_rate"], 1.0, split)
                self.assertEqual(rows["rates"]["greedy"]["by_reason"], {}, split)
            self.assertEqual(
                summary["splits"]["counterfactual"]["counterfactual_pairs_both_right_greedy"],
                {"n": 40, "both_right": 40},
            )
            sizes = sorted({n for n, _, _ in engine.calls})
            self.assertEqual(sizes[-1], 7)  # batches never exceed the size asked for
            self.assertEqual({seed for _, seed, _ in engine.calls}, {None, 7})  # greedy, then the sampled seed
            manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(
                hashlib.sha256((out / "verdicts.jsonl").read_bytes()).hexdigest(),
                manifest["sha256"]["verdicts.jsonl"]["sha256"],
            )
            self.assertNotIn(b"\r", (out / "verdicts.jsonl").read_bytes())

    def test_defects_are_counted_by_reason(self):
        def defect(case, reply):
            if case.get("canary"):
                return reply
            answer = (
                dict(case["answer"], rule="R1") if case["answer"]["rule"] != "R1" else dict(case["answer"], rule="R2")
            )
            return "<answer>" + json.dumps(answer) + "</answer>"

        with tempfile.TemporaryDirectory() as td:
            out = self.run_fake(pathlib.Path(td), FakeEngine(defect))
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["splits"]["eval_seen"]["rates"]["greedy"]["by_reason"], {"rule": 76})
            self.assertEqual(summary["splits"]["canary"]["rates"]["greedy"]["pass_rate"], 1.0)

    def test_the_summary_reports_the_cap_and_the_clock_from_recorded_decodes(self):
        with tempfile.TemporaryDirectory() as td:
            out = self.run_fake(pathlib.Path(td), TracedEngine())
            rows = [json.loads(line) for line in (out / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 432)  # 76 + 80 + 60 cases, greedy and one sampled seed
            self.assertTrue(all(row["thinking"] == "the model's own thinking" for row in rows))
            self.assertFalse(any("the model's own thinking" in row["reply"] for row in rows))  # never in what is scored
            self.assertTrue(all(row["pass"] for row in rows))  # a perfect engine still scores 1.0 with its trace beside it
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual((summary["schema"], summary["reasoning_effort"]), ("ft-inkling/eval-v2", "template default (0.9)"))
            decode = summary["splits"]["canary"]["decode"]
            self.assertEqual((decode["batches"], decode["by_mode"]["greedy"]["n"]), (18, 60))  # 60 cases in batches of 7, twice
            # the first member of every even-numbered batch ran to the cap: batches 0..8 greedy, 9..17 sampled
            self.assertEqual((decode["by_mode"]["greedy"]["capped"], decode["by_mode"]["sampled"]["capped"]), (5, 4))
            self.assertEqual(decode["by_mode"]["greedy"]["new_tokens"]["max"], 46)
            self.assertGreaterEqual(decode["seconds"], 0)
            self.assertIn("generated_tokens_per_second", decode)

    def test_the_effort_reaches_the_engine_and_an_unknown_name_is_refused_before_any_engine_loads(self):
        seen = []
        saved, cli.load_engine = cli.load_engine, lambda spec, **kwargs: seen.append((spec, kwargs)) or FakeEngine()
        try:
            with tempfile.TemporaryDirectory() as td, contextlib.redirect_stderr(io.StringIO()):
                data = pathlib.Path(td) / "data"
                task.main(["--out-dir", str(data)])
                common = ["run", "--engine", "fake:model", "--data", str(data), "--splits", "canary", "--seeds", ""]
                code = cli.main([*common, "--out-dir", str(pathlib.Path(td) / "low"), "--reasoning-effort", "low"])
                self.assertEqual(code, 0)
                with self.assertRaises(SystemExit) as refused:
                    cli.main([*common, "--out-dir", str(pathlib.Path(td) / "other"), "--reasoning-effort", "as much as possible"])
                self.assertEqual(refused.exception.code, 2)
        finally:
            cli.load_engine = saved
        self.assertEqual(seen, [("fake:model", {"reasoning_effort": "low"})])  # the second command loaded no engine

    def test_a_slice_is_even_over_the_split_the_same_every_time_and_recorded(self):
        cases = SPLITS["eval_seen"]
        spread = (0, 4, 9, 14, 19, 23, 28, 33, 38, 42, 47, 52, 57, 61, 66, 71)  # sixteen of the seventy-six
        self.assertEqual([case["id"] for case in cli.take_slice(cases, 16)], [cases[index]["id"] for index in spread])
        self.assertEqual([case["id"] for case in cli.take_slice(cases, 16)], [case["id"] for case in cli.take_slice(cases, 16)])
        self.assertIs(cli.take_slice(cases, len(cases)), cases)
        self.assertIs(cli.take_slice(cases, None), cases)
        twins = cli.take_slice(SPLITS["counterfactual"], 20)  # a twins slice is whole pairs
        chosen = {case["id"] for case in twins}
        self.assertEqual((len(twins), sum(1 for case in twins if case.get("twin_of"))), (20, 10))
        self.assertTrue(all(case["twin_of"] in chosen for case in twins if case.get("twin_of")))
        self.assertEqual(cli.parse_slices("eval_seen:16,counterfactual:8"), {"eval_seen": 16, "counterfactual": 8})
        self.assertEqual(cli.parse_slices(""), {})
        for bad in ("eval_seen", "eval_seen:x", "eval_seen:0", "eval_seen:16,eval_seen:8", "eval_seen:16:2"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                cli.parse_slices(bad)
        with tempfile.TemporaryDirectory() as td:
            data = pathlib.Path(td) / "data"
            task.main(["--out-dir", str(data)])
            saved, cli.load_engine = cli.load_engine, lambda spec: FakeEngine()
            try:
                out = pathlib.Path(td) / "e"
                code = cli.main(
                    ["run", "--engine", "fake:model", "--data", str(data), "--splits", "eval_seen,canary", "--seeds", "", "--slice", "eval_seen:16", "--out-dir", str(out)]
                )
            finally:
                cli.load_engine = saved
            self.assertEqual(code, 0)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                (summary["slice"], summary["splits"]["eval_seen"]["cases"], summary["splits"]["canary"]["cases"]), ({"eval_seen": 16}, 16, 60)
            )

    def test_every_batch_says_its_clock_and_its_tokens_as_it_happens(self):
        lines = []
        cli.evaluate(TracedEngine(), cli.take_slice(SPLITS["eval_seen"], 5), seeds=[], max_new_tokens=160, batch_size=2, log=lines.append)
        self.assertEqual(len(lines), 4)  # three batches of the five cases, then the mode's own line
        self.assertRegex(lines[0], r"^   batch 1 \(greedy\): 2 cases in \d+\.\d s, 81 new tokens, 1 at the cap$")  # 40 + 41 tokens
        self.assertRegex(lines[1], r"^   batch 2 \(greedy\): 2 cases in \d+\.\d s, 81 new tokens, 0 at the cap$")
        self.assertRegex(lines[2], r"^   batch 3 \(greedy\): 1 cases in \d+\.\d s, 40 new tokens, 1 at the cap$")  # an even-numbered batch
        self.assertRegex(lines[3], r"^   greedy: 5 cases, pass rate 1\.000$")
        plain = []
        cli.evaluate(FakeEngine(), SPLITS["canary"][:3], seeds=[], max_new_tokens=160, batch_size=2, log=plain.append)
        self.assertRegex(plain[0], r"^   batch 1 \(greedy\): 2 cases in \d+\.\d s$")  # an engine that records nothing: the clock alone

    def test_each_split_is_written_as_it_ends_so_a_stopped_run_keeps_what_completed(self):
        with tempfile.TemporaryDirectory() as td:
            data = pathlib.Path(td) / "data"
            task.main(["--out-dir", str(data)])
            saved, cli.load_engine = cli.load_engine, lambda spec: FakeEngine()
            try:
                out = pathlib.Path(td) / "e"
                with self.assertRaises((FileNotFoundError, KeyError)):  # no such split file, or none in the MANIFEST
                    cli.main(["run", "--engine", "fake:model", "--data", str(data), "--splits", "canary,nosuchsplit", "--seeds", "", "--out-dir", str(out)])
            finally:
                cli.load_engine = saved
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(list(summary["splits"]), ["canary"])
            manifest = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
            self.assertEqual(hashlib.sha256((out / "verdicts.jsonl").read_bytes()).hexdigest(), manifest["sha256"]["verdicts.jsonl"]["sha256"])

    def test_a_split_changed_after_generation_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            data = pathlib.Path(td) / "data"
            task.main(["--out-dir", str(data)])
            (data / "canary.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(AssertionError):
                cli.load_cases(data, "canary")

    def test_mcnemar_exact_matches_the_binomial_tables(self):
        self.assertEqual(cli.mcnemar_exact({"a": 0, "b": 0, "c": 0}, {"a": 1, "b": 1, "c": 1}), (3, 0, 0.25))
        eight = cli.mcnemar_exact({str(i): 0 for i in range(8)}, {str(i): 1 for i in range(8)})
        self.assertEqual(eight[:2], (8, 0))
        self.assertLess(abs(eight[2] - 2 / 256), 1e-6)  # two tails of a fair coin over eight items, to six decimals
        self.assertEqual(cli.mcnemar_exact({"a": 0, "b": 1}, {"a": 1, "b": 0}), (1, 1, 1.0))
        self.assertEqual(cli.mcnemar_exact({"a": 1}, {"a": 1}), (0, 0, 1.0))

    def test_compare_pairs_items_and_bootstraps(self):
        def arm(values, sampled=None):
            rows = []
            for index, value in enumerate(values):
                rows.append({"split": "s", "id": str(index), "mode": "greedy", "seed": None, "pass": bool(value)})
                for seed, drawn in ((1, sampled[index] if sampled else value), (2, value)):
                    rows.append({"split": "s", "id": str(index), "mode": "sampled", "seed": seed, "pass": bool(drawn)})
            return rows

        rows = cli.compare(arm([1, 0, 0]), arm([1, 1, 1]))["s"]
        for mode in ("greedy", "sampled"):
            self.assertEqual(
                rows[mode],
                {
                    "n": 3,
                    "base_pass_rate": 0.3333,
                    "trained_pass_rate": 1.0,
                    "delta": 0.6667,
                    "delta_ci95_bootstrap": [0.0, 1.0],
                    "mcnemar_exact": {"trained_only_passes": 2, "base_only_passes": 0, "p": 0.5},
                },
                mode,
            )
        half = cli.compare(arm([1, 0]), arm([1, 1], sampled=[1, 0]))["s"]["sampled"]
        self.assertEqual(half["trained_pass_rate"], 0.75)
        self.assertEqual(half["delta"], 0.25)
        self.assertEqual(
            half["mcnemar_exact"], {"trained_only_passes": 1, "base_only_passes": 0, "p": 1.0}
        )  # a half counts as a pass
        low, high = cli.bootstrap_ci(
            [0.0, 1.0] * 50
        )  # a coin flip over a hundred items: the interval is about two sevenths wide
        self.assertTrue(0.35 <= low <= 0.45 and 0.55 <= high <= 0.65, (low, high))
        with self.assertRaises(AssertionError):
            cli.compare(arm([1]), arm([1, 0]))

    def test_cut_keeps_the_first_answer_block(self):
        self.assertEqual(
            cli.cut("  think...\n<answer>{}</answer>\nmore<answer>{}</answer>"), "think...\n<answer>{}</answer>"
        )
        self.assertEqual(cli.cut("no block here"), "no block here")

    def test_engine_module_is_named_not_imported_until_asked_for(self):
        self.assertNotIn("engine_transformers", sys.modules)
        self.assertNotIn("torch", sys.modules)


def git_bash() -> str | None:
    """A bash that runs the lane's script the way an instance would: Git's, never the WSL launcher in System32."""
    for candidate in (shutil.which("bash"), r"C:\Program Files\Git\bin\bash.exe"):
        if candidate and pathlib.Path(candidate).is_file() and "system32" not in candidate.lower():
            return candidate
    return None


STUB_DOCKER = '#!/usr/bin/env bash\necho "docker $*" >> "$STUB_LOG"\nexit 0\n'
STUB_PYTHON_REAL = '#!/usr/bin/env bash\necho "python3 $*" >> "$STUB_LOG"\nexec "$FT_TEST_PY" -B -X utf8 "$@"\n'
STUB_PYTHON_BARREN = '#!/usr/bin/env bash\necho "python3 $*" >> "$STUB_LOG"\nexit 0\n'


class ReproduceStages(unittest.TestCase):
    """reproduce.sh's stages in composition, at $0: the real script under Git Bash, the real data generator, and a
    `docker` that only logs. A stage that reads a file no stage wrote fails here, not on an instance.

    The trainer reads the dataset path the config names, so each run works on a copy of the lane folder in which that
    one line names the test's own scratch; nothing is written outside the test's temp folder."""

    def setUp(self):
        bash = git_bash()
        if bash is None:
            self.skipTest("no Git Bash on this machine")
        self.bash = bash
        self.work = pathlib.Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work, True)
        self.scratch, self.log, self.lane = self.work / "scratch", self.work / "calls.log", self.work / "ft_inkling"
        shutil.copytree(HERE.parent, self.lane, ignore=shutil.ignore_patterns("__pycache__", "tests"))
        self.to_posix = lambda path: subprocess.run(  # noqa: E731 — what Git Bash calls a Windows path
            [bash, "-c", 'cygpath -u "$1"', "-", str(path)], capture_output=True, text=True, encoding="utf-8", check=True
        ).stdout.strip()
        scratch = self.to_posix(self.scratch)
        config = self.lane / "configs" / "sft_inkling2_mini_lora.yaml"
        config.write_text(
            config.read_text(encoding="utf-8").replace(
                "- /tmp/ft_inkling/data/sft_train.jsonl", f"- {scratch}/data/sft_train.jsonl"
            ),
            encoding="utf-8",
            newline="\n",
        )

    def run_stage(self, stage: str, python_stub: str) -> tuple[int, str, list[str]]:
        """(exit code, what the script printed, what it called, in order)."""
        self.log.write_text("", encoding="utf-8", newline="\n")
        shutil.rmtree(self.scratch, ignore_errors=True)
        folder = self.work / "bin"
        folder.mkdir(exist_ok=True)
        (folder / "docker").write_text(STUB_DOCKER, encoding="utf-8", newline="\n")
        (folder / "python3").write_text(python_stub, encoding="utf-8", newline="\n")
        env = {**os.environ, "FT_TEST_PY": self.to_posix(sys.executable)}
        command = (
            f'export PATH="{self.to_posix(folder)}:$PATH" STUB_LOG="{self.to_posix(self.log)}" '
            f'SCRATCH="{self.to_posix(self.scratch)}"; chmod +x "{self.to_posix(folder)}"/*; '
            f'bash "{self.to_posix(self.lane / "reproduce.sh")}" "--stage={stage}"'
        )
        done = subprocess.run([self.bash, "-c", command], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=900)
        calls = self.log.read_text(encoding="utf-8").splitlines()
        return done.returncode, done.stdout + done.stderr, calls

    def test_smoke_on_an_empty_scratch_generates_the_data_before_it_trains(self):
        code, text, calls = self.run_stage("smoke", STUB_PYTHON_REAL)
        data = self.scratch / "data" / "sft_train.jsonl"
        self.assertEqual(code, 0, text[-800:])
        self.assertTrue(data.is_file() and data.stat().st_size > 0)
        self.assertEqual(len(data.read_text(encoding="utf-8").splitlines()), 600)
        self.assertEqual(len(calls), 4, str(calls))
        self.assertTrue(calls[0].startswith("python3 ") and "adjudicate_v1.py" in calls[0], calls[0])
        for call in calls[1:3]:  # the base decode first: the engine's path, before any trainer
            self.assertTrue(call.startswith("docker ") and "eval_model_cli.py" in call, call)
            for flag in ("--splits eval_seen,canary", "--slice eval_seen:16", "--max-new-tokens 2048", "--batch-size 8"):
                self.assertIn(flag, call, call)
        self.assertIn("--reasoning-effort low", calls[1])  # the lower effort first: the measurement the effort is chosen from
        self.assertNotIn("--reasoning-effort", calls[2])  # then the template's default
        self.assertTrue(calls[1].endswith("/eval/smoke/low") and calls[2].endswith("/eval/smoke/default"), str(calls[1:3]))
        self.assertTrue(calls[3].startswith("docker ") and "scripts/training/sft.py" in calls[3], calls[3])  # then the steps

    def test_every_training_or_eval_stage_generates_the_data_first(self):
        for stage in ("train", "eval", "all"):
            with self.subTest(stage=stage):
                _code, _text, calls = self.run_stage(stage, STUB_PYTHON_REAL)
                self.assertGreaterEqual(len(calls), 2, str(calls))
                self.assertTrue(calls[0].startswith("python3 ") and "adjudicate_v1.py" in calls[0], calls[0])
                self.assertTrue(all(call.startswith("docker ") for call in calls[1:]), str(calls))

    def test_data_alone_runs_the_generator_and_nothing_else(self):
        code, text, calls = self.run_stage("data", STUB_PYTHON_REAL)
        self.assertEqual((code, len(calls)), (0, 1), text[-500:] + str(calls))
        self.assertTrue(calls[0].startswith("python3 "), calls[0])
        self.assertTrue((self.scratch / "data" / "sft_train.jsonl").stat().st_size > 0)

    def test_preflight_launches_nothing(self):
        code, text, calls = self.run_stage("preflight", STUB_PYTHON_REAL)
        self.assertEqual((code, calls), (0, []), text[-500:] + str(calls))
        self.assertIn("[PASS] ft_inkling/configs/sft_inkling2_mini_lora.yaml", text)

    def test_a_generator_that_wrote_nothing_stops_every_training_stage_before_docker(self):
        for stage in ("smoke", "train", "eval"):
            with self.subTest(stage=stage):
                code, text, calls = self.run_stage(stage, STUB_PYTHON_BARREN)
                self.assertEqual(code, 1, text[-500:])
                self.assertIn("is missing or empty after the data stage", text)
                self.assertIn("/data/sft_train.jsonl", text)  # the path is read from the config, not assumed
                self.assertFalse(any(call.startswith("docker ") for call in calls), str(calls))


class TracedEngine(FakeEngine):
    """The fake, recording what the real engine records: the thinking beside the answer, the tokens, the cap's reach."""

    def generate(self, prompts, *, seed, max_new_tokens):
        replies = super().generate(prompts, seed=seed, max_new_tokens=max_new_tokens)
        number = len(self.calls) - 1  # the batch being answered, counted across modes
        self.traces = [
            {
                "reply": reply,
                "thinking": "the model's own thinking",
                "channels": True,
                "new_tokens": 40 + index,
                "capped": index == 0 and number % 2 == 0,
            }
            for index, reply in enumerate(replies)
        ]
        return replies


# One assistant turn, rendered as the release's chat_template.jinja renders it, and the same turn as the smoke of
# Dec 8, 18:03 CT read it: decoded with `skip_special_tokens=True`, which dropped every boundary.
TURN = (
    "<|message_model|><|content_thinking|>Eleven words, then one more: twelve.<|end_message|>"
    "<|message_model|><|content_text|>12<|end_message|><|content_model_end_sampling|>"
)
AS_THE_SMOKE_READ_IT = "Eleven words, then one more: twelve.12"


class ReplyChannels(unittest.TestCase):
    def canary(self, answer: str) -> dict:
        return next(case for case in SPLITS["canary"] if case["answer"] == answer)

    def test_a_turn_is_split_into_its_thinking_and_its_answer(self):
        parts = reply_channels.split_reply(TURN)
        self.assertEqual(parts, {"channels": True, "thinking": "Eleven words, then one more: twelve.", "content": "12"})

    def test_the_reading_the_smoke_used_fails_the_canary_and_the_channel_reading_passes_it(self):
        case = self.canary("12")
        self.assertEqual(task.score(case, cli.cut(AS_THE_SMOKE_READ_IT)), {"pass": False, "reason": "answer", "detail": ""})
        self.assertEqual(task.score(case, cli.cut(reply_channels.split_reply(TURN)["content"])), {"pass": True, "reason": "", "detail": ""})

    def test_a_sorted_list_with_spaces_passes_as_the_verifier_reads_the_first_line(self):
        case = self.canary("178,242,553,648,936")
        reply = "<|message_model|><|content_thinking|>Sort them.<|end_message|><|message_model|><|content_text|>178, 242, 553, 648, 936<|end_message|>"
        self.assertTrue(task.score(case, reply_channels.split_reply(reply)["content"])["pass"])

    def test_a_turn_cut_inside_its_thinking_has_channels_and_no_answer(self):
        parts = reply_channels.split_reply("<|message_model|><|content_thinking|>KAPPA(1) ETA(2) ETA(3) IOTA(4")
        self.assertEqual((parts["channels"], parts["content"]), (True, ""))
        self.assertTrue(parts["thinking"].startswith("KAPPA(1)"))

    def test_a_model_that_writes_plain_text_keeps_its_whole_text_as_before(self):
        parts = reply_channels.split_reply("<|endoftext|>  <answer>{}</answer>\nThank you.<|content_model_end_sampling|>")
        self.assertEqual(parts, {"channels": False, "thinking": "", "content": "<answer>{}</answer>\nThank you."})

    def test_a_tool_call_is_not_an_answer(self):
        reply = '<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{}}<|end_message|>'
        self.assertEqual(reply_channels.split_reply(reply), {"channels": True, "thinking": "", "content": ""})

    def test_two_answer_blocks_are_joined_as_the_template_joins_them(self):
        reply = "<|message_model|><|content_text|>Reason: deny.<|end_message|><|message_model|><|content_text|>done<|end_message|>"
        self.assertEqual(reply_channels.split_reply(reply)["content"], "Reason: deny.done")

    def test_tokens_are_counted_to_the_end_of_turn_and_the_cap_is_named_when_it_was_reached(self):
        finished = reply_channels.read_generation([5, 6, 7, 99, 0, 0], TURN, max_new_tokens=6, eos_id=99)
        self.assertEqual((finished["new_tokens"], finished["capped"]), (4, False))
        cut = reply_channels.read_generation([5, 6, 7, 8, 9, 10], TURN[:40], max_new_tokens=6, eos_id=99)
        self.assertEqual((cut["new_tokens"], cut["capped"]), (6, True))
        self.assertEqual(finished["reply"], "12")

    def test_a_release_that_no_longer_names_the_markers_is_refused_before_any_generation(self):
        class Tokenizer:
            def __init__(self, names):
                self.names = names

            def get_added_vocab(self):
                return dict.fromkeys(self.names)

        reply_channels.check_tokenizer(Tokenizer(reply_channels.MARKERS))
        with self.assertRaises(RuntimeError) as caught:
            reply_channels.check_tokenizer(Tokenizer(reply_channels.MARKERS[:2]))
        self.assertIn("['<|end_message|>']", str(caught.exception))

    def test_a_quantile_is_read_off_a_member_of_the_list(self):
        self.assertEqual(reply_channels.quantile(list(range(1, 11)), 0.9), 9)
        self.assertEqual(reply_channels.quantile([5], 0.9), 5)
        self.assertEqual(reply_channels.quantile([1, 2, 3, 4], 0.5), 2)

    def test_the_efforts_are_the_template_s_own_seven(self):
        self.assertEqual(reply_channels.EFFORTS, ("none", "minimal", "low", "medium", "high", "xhigh", "max"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
