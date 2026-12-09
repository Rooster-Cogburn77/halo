"""Unit tests for pipeline/reasoning_stats.py (stdlib only; run: py ft_meta/pipeline/test_reasoning_stats_units.py)."""

from __future__ import annotations

import unittest

import reasoning_stats as rs


class FakeTokenizer:
    """4 chars per token, rounded up — mirrors the measured ~4.0 chars/token."""

    def __call__(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return {"input_ids": [0] * ((len(text) + 3) // 4)}


AUTO = object()


def row(item, seed, passed, reasoning, content="```sql\nSELECT 1;\n```", suite="bird", usage=AUTO, finish="stop"):
    verdict = {
        "item_id": item,
        "seed": seed,
        "suite": suite,
        "passed": passed,
        "reasoning_content": reasoning,
        "content": content,
        "finish_reason": finish,
    }
    if usage is AUTO:
        verdict["usage"] = {"completion_tokens": (len(reasoning) + 3) // 4 + 10, "prompt_tokens": 100}
    elif usage is not None:
        verdict["usage"] = usage  # usage=None writes NO usage key at all
    return verdict


class ReasoningStatsTests(unittest.TestCase):
    def test_exact_tokens_and_chars(self):
        rows = [row("a", 42, True, "x" * 400), row("b", 42, False, "y" * 80)]
        s = rs.summarize(rows, FakeTokenizer())
        self.assertTrue(s["exact_tokens"])
        self.assertEqual(s["reasoning_tokens_exact"]["mean"], 60.0)  # (100 + 20) / 2
        self.assertEqual(s["reasoning_tokens_exact"]["median"], 60.0)
        self.assertEqual(s["reasoning_chars"]["mean"], 240.0)
        self.assertEqual(s["pass_rate"], 0.5)
        self.assertEqual(s["by_suite"]["bird"]["n"], 2)

    def test_without_tokenizer_reports_estimates_and_no_stub_count(self):
        s = rs.summarize([row("a", 42, True, "x" * 400)], None)
        self.assertFalse(s["exact_tokens"])
        self.assertIsNone(s["reasoning_tokens_exact"])
        self.assertEqual(s["reasoning_tokens_est_chars_over_4"]["mean"], 100.0)
        self.assertNotIn("stub_share", s)

    def test_stub_rows_counted(self):
        rows = [row("a", 42, True, "p" * 400), row("b", 42, True, "p" * 40), row("c", 42, False, "")]
        s = rs.summarize(rows, FakeTokenizer())
        self.assertEqual(s["stub_rows_le_tokens"]["20"], 2)  # 10 tokens and 0 tokens
        self.assertEqual(s["stub_share"], round(2 / 3, 4))
        self.assertEqual(s["empty_reasoning_rows"], 1)
        self.assertEqual(s["sample_traces_shortest"][0]["item_id"], "c")

    def test_tercile_pass_rate_orders_with_length(self):
        rows = []
        for i in range(9):
            long_plan = i >= 6
            rows.append(row(f"i{i}", 42, long_plan, "p" * (400 if long_plan else 60)))
        s = rs.summarize(rows, FakeTokenizer())
        t = s["pass_rate_by_reasoning_tercile"]
        self.assertEqual(set(t), {"short", "mid", "long"})  # rank-based: ties at an edge lose no tercile
        self.assertEqual(t["short"], 0.0)
        self.assertEqual(t["mid"], 0.0)
        self.assertEqual(t["long"], 1.0)
        self.assertEqual(s["reasoning_tokens_mean_by_tercile"], {"short": 15.0, "mid": 15.0, "long": 100.0})

    def test_usage_completion_tokens_and_length_finish(self):
        rows = [row("a", 42, True, "x" * 40, usage={"completion_tokens": 50}), row("b", 42, False, "x" * 40, usage=None, finish="length")]
        s = rs.summarize(rows, None)
        self.assertEqual(s["usage_completion_tokens"]["mean"], 50.0)  # the row without usage is skipped
        self.assertEqual(s["finish_reason_length"], 1)

    def test_paired_length_ratio_splits_pass_delta(self):
        base = [row("a", 42, False, "p" * 400), row("b", 42, True, "p" * 400)]
        # arm: item a collapsed to a stub and now fails; item b kept its length and still passes
        arm = [row("a", 42, False, "p" * 40), row("b", 42, True, "p" * 440)]
        p = rs.paired_vs_base(arm, base, FakeTokenizer())
        self.assertEqual(p["n_pairs"], 2)
        self.assertEqual(p["share_items_reasoning_halved"], 0.5)
        self.assertEqual(p["pass_delta_when_reasoning_halved"], {"n": 1, "delta": 0.0})
        self.assertEqual(p["pass_delta_when_reasoning_kept"], {"n": 1, "delta": 0.0})

    def test_paired_detects_loss_on_collapsed_items(self):
        base = [row(f"i{i}", 42, True, "p" * 400) for i in range(4)]
        arm = [row(f"i{i}", 42, i >= 2, "p" * (40 if i < 2 else 400)) for i in range(4)]
        p = rs.paired_vs_base(arm, base, FakeTokenizer())
        self.assertEqual(p["pass_delta_when_reasoning_halved"], {"n": 2, "delta": -1.0})
        self.assertEqual(p["pass_delta_when_reasoning_kept"], {"n": 2, "delta": 0.0})

    def test_empty_inputs(self):
        s = rs.summarize([], FakeTokenizer())
        self.assertEqual(s["n"], 0)
        self.assertEqual(rs.paired_vs_base([], [], None), {"n_pairs": 0})

    def test_median_traces_are_near_the_median(self):
        rows = [row(f"i{i}", 42, True, "p" * n) for i, n in enumerate((40, 80, 120, 160, 1000))]
        s = rs.summarize(rows, None)
        heads = [t["reasoning_chars"] for t in s["sample_traces_median"]]
        self.assertEqual(heads, [120, 80, 160])  # |len - median(120)|, ties broken by item_id ("i1" < "i3")


if __name__ == "__main__":
    unittest.main(verbosity=2)
