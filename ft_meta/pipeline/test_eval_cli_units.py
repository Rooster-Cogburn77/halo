"""Unit tests for the pure helpers of pipeline/eval_model_cli.py (stdlib only; run: py ft_meta/pipeline/test_eval_cli_units.py).

Covers the two peer-review catches of Dec 6: the §17 amendment's scope (Spider probe rows are labelled
`suite: "probe"` inside a MANIFEST whose suite is "ood_real"), and the paired CI's unit (the item, with
its seeds averaged — the same unit the single-arm CI uses).
"""

from __future__ import annotations

import unittest

import eval_model_cli as cli


def suite_of(item):
    return item.get("suite") or "dev"


class OodAmendmentScopeTests(unittest.TestCase):
    def test_spider_probe_rows_match_by_manifest_identity(self):
        # the real shape of probe_oodreal/items_probe.jsonl: every row `suite: "probe"`, MANIFEST `suite: "ood_real"`
        row = {"item_id": "ood-0001", "suite": "probe"}
        self.assertFalse(suite_of(row) == "ood_real")  # a label test can never fire here
        self.assertTrue(cli.is_ood_real_row(row, "ood_real"))

    def test_parametric_probe_rows_do_not_match(self):
        # the parametric probes (B1-B4) are also labelled "probe", under a manifest that is not the Spider corpus
        self.assertFalse(cli.is_ood_real_row({"suite": "probe"}, "probe"))
        self.assertFalse(cli.is_ood_real_row({"suite": "probe"}, ""))
        self.assertFalse(cli.is_ood_real_row({}, ""))

    def test_final_eval_rows_match_by_their_own_label(self):
        self.assertTrue(cli.is_ood_real_row({"suite": "ood_real"}, "eval"))
        self.assertFalse(cli.is_ood_real_row({"suite": "dev"}, "eval"))
        self.assertTrue(cli.is_ood_real_row({"band": "ood_real"}, "eval"))

    def test_label_match_is_case_and_whitespace_insensitive(self):
        self.assertTrue(cli.is_ood_real_row({"suite": " OOD_REAL "}, ""))
        self.assertTrue(cli.is_ood_real_row({"suite": "probe"}, "Ood_real"))

    def test_non_string_labels_are_ignored(self):
        self.assertFalse(cli.is_ood_real_row({"suite": None, "band": 3}, None))

    def test_mark_counts_and_flags_only_ood_rows(self):
        scored = [
            {"item_id": "a", "suite": "ood_real"},
            {"item_id": "b", "suite": "dev"},
            {"item_id": "c", "suite": "fresh"},
            {"item_id": "d", "suite": "ood_real"},
        ]
        self.assertEqual(cli.mark_ood_permutation(scored, "eval"), 2)
        self.assertEqual([i["item_id"] for i in scored if i.get("_ood_perm")], ["a", "d"])

    def test_mark_on_the_spider_probe_flags_every_row(self):
        scored = [{"item_id": f"ood-{i:04d}", "suite": "probe"} for i in range(50)]
        self.assertEqual(cli.mark_ood_permutation(scored, "ood_real"), 50)
        self.assertTrue(all(i.get("_ood_perm") for i in scored))

    def test_mark_nothing_returns_zero(self):
        scored = [{"item_id": "a", "suite": "probe"}]
        self.assertEqual(cli.mark_ood_permutation(scored, "probe"), 0)
        self.assertNotIn("_ood_perm", scored[0])


class PairedItemDeltaTests(unittest.TestCase):
    def test_each_item_is_averaged_over_its_seeds_and_unmatched_pairs_skipped(self):
        def res(item_id, seed, passed):
            return ({"item_id": item_id, "suite": "bird"}, seed, {}, cli.Verdict(passed, "x"))

        baseline = {("a", 42): 1.0, ("a", 137): 0.0, ("b", 42): 0.0, ("b", 137): 0.0}
        results = [res("a", 42, False), res("a", 137, True), res("b", 42, True), res("b", 137, True), res("zz", 42, True)]
        deltas = cli.paired_item_deltas(results, baseline, suite_of)
        self.assertEqual(set(deltas), {"bird"})
        self.assertEqual(deltas["bird"], {"a": 0.0, "b": 1.0})  # a: (-1 + 1) / 2 ; b: (+1 + 1) / 2 ; zz unmatched

    def test_suites_are_kept_apart(self):
        def res(item_id, suite, seed):
            return ({"item_id": item_id, "suite": suite}, seed, {}, cli.Verdict(True, "x"))

        baseline = {("a", 42): 0.0, ("b", 42): 1.0}
        deltas = cli.paired_item_deltas([res("a", "bird", 42), res("b", "probe", 42)], baseline, suite_of)
        self.assertEqual(deltas, {"bird": {"a": 1.0}, "probe": {"b": 0.0}})

    def test_item_level_bootstrap_runs_on_the_result(self):
        def res(i, seed, passed):
            return ({"item_id": f"i{i}", "suite": "bird"}, seed, {}, cli.Verdict(passed, "x"))

        baseline = {(f"i{i}", s): (i % 2 == 0) for i in range(30) for s in (42, 137)}
        results = [res(i, s, (i + s) % 3 != 0) for i in range(30) for s in (42, 137)]
        deltas = cli.paired_item_deltas(results, baseline, suite_of)["bird"]
        self.assertEqual(len(deltas), 30)
        lo, hi = cli.bootstrap_ci(deltas)
        self.assertIsInstance((lo, hi), tuple)
        self.assertLessEqual(lo, hi)
        self.assertTrue(all(len({round(v, 12)}) >= 1 for v in deltas.values()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
