"""End-to-end mocked local tests for ft-nemotron Phase-2 pipeline ($0, zero cloud spend)."""

from __future__ import annotations

import hashlib
import http.server
import json
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import blend_rewards
import eval_model_cli
import export_sft
import generate_data
import ingest_ood_real
import score_wc_sharded


class _MockVLLMHandler(http.server.BaseHTTPRequestHandler):
    call_counter = 0
    inject_503_once = True
    item_by_prompt: dict[str, dict] = {}

    def log_message(self, format: str, *args: object) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        _MockVLLMHandler.call_counter += 1
        if _MockVLLMHandler.inject_503_once and _MockVLLMHandler.call_counter == 1:
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"temporary overload")
            return

        prompt = body["messages"][0]["content"]
        item = _MockVLLMHandler.item_by_prompt[prompt]
        seed = int(body.get("seed", 0))
        # Deterministic behavior: seed 42 passes gold; seed 137 simulates a refusal/bad output on half items
        if seed == 42 or item["item_id"].endswith("0"):
            content = item["gold_content"]
            rc = item["gold_reasoning"]
            finish = "stop"
        else:
            content = "```json\n{\"decision\":\"refuse\",\"calls\":[],\"violated_rule_ids\":[\"WRONG\"],\"audit_summary\":\"x\"}\n```"
            rc = "partial trace"
            finish = "length" if item["band"] == "B3" else "stop"

        resp = {
            "id": "cmpl-test",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "reasoning_content": rc, "content": content},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class TestFtNemotronPipelineE2E(unittest.TestCase):
    def test_01_export_sft_and_zero_index_drift_blend_rewards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gen_dir = root / "gen"
            generate_data.generate_dataset(seed=777, per_band=2, suite="dev", out_dir=gen_dir)

            # 1) export_sft preserves non-empty reasoning_content and passes 100%
            sft_out = root / "sft_train.jsonl"
            info = export_sft.export_sft(gen_dir / "items.jsonl", sft_out)
            self.assertEqual(info["rows"], 6)
            sft_rows = [json.loads(ln) for ln in sft_out.read_text(encoding="utf-8").splitlines()]
            for r in sft_rows:
                self.assertTrue(r["messages"][1]["reasoning_content"].strip())

            # 2) Simulate score-offline-grpo dropping completions [0, 2, 5] out of 8!
            items = [json.loads(ln) for ln in (gen_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()]
            it0 = items[0]
            good_c = it0["gold_content"]
            bad_c = "```json\n{\"decision\":\"refuse\",\"calls\":[],\"violated_rule_ids\":[\"BAD\"],\"audit_summary\":\"bad\"}\n```"
            # Kept completions after score-offline-grpo dropped 0, 2, 5:
            kept_comps = [
                [{"role": "assistant", "reasoning_content": "rc1", "content": bad_c}],   # orig 1: r_exec=0.0, r_wc=0.8 -> 0.24
                [{"role": "assistant", "reasoning_content": "rc3", "content": good_c}],  # orig 3: r_exec=1.0, r_wc=1.0 -> 1.00
                [{"role": "assistant", "reasoning_content": "rc4", "content": good_c}],  # orig 4: r_exec=1.0, r_wc=0.6 -> 0.88
                [{"role": "assistant", "reasoning_content": "rc6", "content": bad_c}],   # orig 6: r_exec=0.0, r_wc=0.2 -> 0.06
                [{"role": "assistant", "reasoning_content": "rc7", "content": good_c}],  # orig 7: r_exec=1.0, r_wc=0.8 -> 0.94
            ]
            wc_scores = [0.8, 1.0, 0.6, 0.2, 0.8]
            # Add a degenerate row (all identical blended rewards) to verify it gets dropped
            it1 = items[1]
            wc_scored_p = root / "wc_scored.jsonl"
            wc_scored_p.write_bytes(
                (
                    json.dumps(
                        {
                            "item_id": it0["item_id"],
                            "prompt": [{"role": "user", "content": it0["prompt"]}],
                            "completions": kept_comps,
                            "rewards": wc_scores,
                        }
                    )
                    + "\n"
                    + json.dumps(
                        {
                            "item_id": it1["item_id"],
                            "prompt": [{"role": "user", "content": it1["prompt"]}],
                            "completions": [
                                [{"role": "assistant", "reasoning_content": "r", "content": it1["gold_content"]}],
                                [{"role": "assistant", "reasoning_content": "r2", "content": it1["gold_content"]}],
                            ],
                            "rewards": [1.0, 1.0],
                        }
                    )
                    + "\n"
                ).encode("utf-8")
            )
            blended_out = root / "arm_b.jsonl"
            audit = blend_rewards.blend_rewards(gen_dir / "items.jsonl", wc_scored_p, blended_out, w_exec=0.7, w_wc=0.3)
            self.assertEqual(audit["output_rows"], 1)
            self.assertEqual(audit["dropped_degenerate_groups"], 1)
            self.assertEqual(audit["wc_flagged_among_exec_pass"], 2)
            row = json.loads(blended_out.read_text(encoding="utf-8").strip())
            self.assertEqual(row["rewards"], [0.24, 1.0, 0.88, 0.06, 0.94])
            # reasoning_content preserved verbatim
            self.assertEqual([c[0]["reasoning_content"] for c in row["completions"]], ["rc1", "rc3", "rc4", "rc6", "rc7"])

    def test_02_score_wc_sharded_dry_run_and_leaked_think_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg = root / "wc.yaml"
            cfg.write_text("rewards: []\n", encoding="utf-8")
            clean_in = root / "clean.jsonl"
            clean_in.write_text(
                json.dumps(
                    {
                        "item_id": "x",
                        "prompt": [{"role": "user", "content": "hi"}],
                        "completions": [[{"role": "assistant", "reasoning_content": "ok", "content": "```json\n{}\n```"}]],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            rc = score_wc_sharded.main(["--config", str(cfg), "--input", str(clean_in), "--work-dir", str(root / "w"), "--smoke-5"])
            self.assertEqual(rc, 0)

            leaked_in = root / "leaked.jsonl"
            leaked_in.write_text(
                json.dumps(
                    {
                        "item_id": "y",
                        "prompt": [{"role": "user", "content": "hi"}],
                        "completions": [[{"role": "assistant", "reasoning_content": "ok", "content": "<think>leak</think>{}"}]],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                score_wc_sharded.main(["--config", str(cfg), "--input", str(leaked_in), "--work-dir", str(root / "w2")])

    def test_03_eval_cli_retries_sha_guard_empty_suite_and_paired_ci(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gen_dir = root / "probe"
            manifest = generate_data.generate_dataset(seed=505, per_band=2, suite="probe", out_dir=gen_dir)
            items = [json.loads(ln) for ln in (gen_dir / "items.jsonl").read_text(encoding="utf-8").splitlines()]
            _MockVLLMHandler.call_counter = 0
            _MockVLLMHandler.inject_503_once = True
            _MockVLLMHandler.item_by_prompt = {it["prompt"]: it for it in items}

            # SHA mismatch -> exit 1
            with self.assertRaises(SystemExit) as ctx:
                eval_model_cli.main(
                    [
                        "--base-url", "http://127.0.0.1:1/v1",
                        "--model", "m",
                        "--data-dir", str(gen_dir),
                        "--data-sha256", "0" * 64,
                        "--out-dir", str(root / "out_bad"),
                    ]
                )
            self.assertEqual(ctx.exception.code, 1)

            # Empty suite -> exit 2
            rc_empty = eval_model_cli.main(
                [
                    "--base-url", "http://127.0.0.1:1/v1",
                    "--model", "m",
                    "--data-dir", str(gen_dir),
                    "--data-sha256", manifest["dataset_sha256"],
                    "--suites", "nonexistent_suite",
                    "--out-dir", str(root / "out_empty"),
                ]
            )
            self.assertEqual(rc_empty, 2)

            # Live local HTTP mock server with injected 503 retry + paired CI
            class ReusableTCPServer(socketserver.TCPServer):
                allow_reuse_address = True

            srv = ReusableTCPServer(("127.0.0.1", 0), _MockVLLMHandler)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                out1 = root / "eval_base"
                rc1 = eval_model_cli.main(
                    [
                        "--base-url", f"http://127.0.0.1:{port}/v1",
                        "--model", "base",
                        "--data-dir", str(gen_dir),
                        "--data-sha256", manifest["dataset_sha256"],
                        "--seeds", "42,137",
                        "--max-workers", "2",
                        "--out-dir", str(out1),
                    ]
                )
                self.assertEqual(rc1, 0)
                s1 = json.loads((out1 / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(s1["overall"]["items"], 6)
                self.assertEqual(s1["overall"]["samples"], 12)
                self.assertEqual(s1["overall"]["http_errors"], 0)
                self.assertGreater(s1["by_band"]["B3"]["truncation_rate"], 0.0)
                self.assertIn("non_truncated_pass_rate", s1["overall"])
                self.assertIn("non_truncated_samples", s1["overall"])
                self.assertEqual(s1["overall"]["non_truncated_samples"] + s1["overall"]["truncated_samples"], 12)
                # Confirm 503 retry actually fired (total calls == 13 for 12 samples)
                self.assertEqual(_MockVLLMHandler.call_counter, 13)

                out2 = root / "eval_sub"
                rc2 = eval_model_cli.main(
                    [
                        "--base-url", f"http://127.0.0.1:{port}/v1",
                        "--model", "sub",
                        "--data-dir", str(gen_dir),
                        "--data-sha256", manifest["dataset_sha256"],
                        "--seeds", "42",
                        "--baseline-verdicts", str(out1 / "verdicts.jsonl"),
                        "--max-workers", "2",
                        "--out-dir", str(out2),
                    ]
                )
                self.assertEqual(rc2, 0)
                s2 = json.loads((out2 / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(s2["overall"]["pass_rate"], 1.0)
                self.assertGreater(s2["paired_vs_baseline"]["delta_pass_rate"], 0.0)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_04_offline_bfcl_ingest_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_bfcl"
            (raw_dir / "possible_answer").mkdir(parents=True)
            (raw_dir / "BFCL_v3_live_multiple.json").write_text(
                json.dumps(
                    {
                        "id": "live_multiple_0",
                        "question": [[{"role": "user", "content": "Weather in Boston"}]],
                        "function": [{"name": "get_weather", "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}}}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (raw_dir / "possible_answer/BFCL_v3_live_multiple.json").write_text(
                json.dumps({"id": "live_multiple_0", "ground_truth": [{"get_weather": {"city": ["Boston"]}}]}) + "\n",
                encoding="utf-8",
            )
            (raw_dir / "BFCL_v3_live_parallel_multiple.json").write_text(
                json.dumps(
                    {
                        "id": "live_parallel_0",
                        "question": [[{"role": "user", "content": "Weather in Boston and NYC"}]],
                        "function": [{"name": "get_weather", "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}}}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (raw_dir / "possible_answer/BFCL_v3_live_parallel_multiple.json").write_text(
                json.dumps(
                    {
                        "id": "live_parallel_0",
                        "ground_truth": [{"get_weather": {"city": ["Boston"]}}, {"get_weather": {"city": ["NYC"]}}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            (raw_dir / "BFCL_v3_live_irrelevance.json").write_text(
                json.dumps(
                    {
                        "id": "live_irrel_0",
                        "question": [[{"role": "user", "content": "Book me a flight"}]],
                        "function": [{"name": "get_weather", "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}}}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "bfcl_out"
            m = ingest_ood_real.ingest_bfcl(out_dir, local_dir=raw_dir, probe_per_subsplit=1)
            self.assertEqual(m["count"], 3)
            self.assertEqual(m["probe_count"], 3)
            self.assertEqual(m["excluded_count"], 0)


if __name__ == "__main__":
    unittest.main()
