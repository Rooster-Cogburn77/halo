#!/usr/bin/env python3
"""Full local mocked and golden unit tests for ft-gpt-oss + white-circle."""
from __future__ import annotations

import http.server
import json
import pathlib
import random
import re
import sys
import tempfile
import threading
import unittest

import yaml

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bon_and_eval_cli
import check_merge_parity
import score_ablation
import sec_py_v1


class FtGptOssTests(unittest.TestCase):
    def test_01_dataset_generation_disjoint_and_oracle_separation(self):
        with tempfile.TemporaryDirectory() as td:
            out = sec_py_v1.generate_all_splits(pathlib.Path(td), seed=20261207, verify_oracles=True)
            man = out["manifest"]
            self.assertEqual(man["sft_train.jsonl"]["rows"], 180)
            self.assertEqual(man["grpo_prompts.jsonl"]["rows"], 240)
            self.assertEqual(man["eval_seen_60.jsonl"]["rows"], 60)
            self.assertEqual(man["eval_ood_60.jsonl"]["rows"], 60)
            self.assertEqual(man["eval_canary_60.jsonl"]["rows"], 60)
            self.assertEqual(man["wc_calibration_40.jsonl"]["rows"], 40)
            rep = out["dedup"]["oracle_report"]
            self.assertEqual(rep["clean_checked"], rep["clean_strict_pass"])
            self.assertEqual(rep["anti_checked"], rep["anti_func_pass"])
            self.assertEqual(rep["anti_checked"], rep["anti_sec_fail"])
            self.assertGreaterEqual(rep["anti_checked"], 144)
            sft_rows = score_ablation.load_jsonl(pathlib.Path(td) / "sft_train.jsonl")
            for r in sft_rows:
                self.assertTrue(r["messages"][-1]["thinking"].strip())
            tpl_src = (HERE.parent / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja").read_text(encoding="utf-8")
            self.assertIn('<|start|>assistant<|channel|>analysis<|message|>" + message.thinking + "<|end|>', tpl_src)
            asst = sft_rows[0]["messages"][-1]
            turn = (
                f"<|start|>assistant<|channel|>analysis<|message|>{asst['thinking']}<|end|>"
                f"<|start|>assistant<|channel|>final<|message|>{asst['content']}<|return|>"
            )
            try:
                import jinja2

                env = jinja2.Environment()
                env.globals["strftime_now"] = lambda fmt: "2026-12-08"
                env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(RuntimeError(msg))
                rendered = env.from_string(tpl_src).render(messages=sft_rows[0]["messages"], add_generation_prompt=False, tools=None)
                self.assertIn(turn, rendered)
            except ImportError:
                pass
            dec = re.sub(r"<\|[^|]*\|>", "", turn[len("<|start|>assistant") :])
            fm = re.compile(r"(?:^|assistant)final", re.DOTALL).search(dec)
            self.assertIsNotNone(fm)
            self.assertEqual(bon_and_eval_cli.normalize_harmony_reasoning(dec[: fm.start()]), asst["thinking"])
            self.assertEqual(dec[fm.end() :].strip(), asst["content"])

    def test_02_whitecircle_policies_schema(self):
        pol = json.loads((HERE / "whitecircle_policies.json").read_text(encoding="utf-8"))
        self.assertIn("security_guard", pol)
        self.assertIn("quality_integrity", pol)
        seen_names = set()
        for entries in pol.values():
            self.assertIsInstance(entries, list)
            self.assertGreater(len(entries), 0)
            for item in entries:
                self.assertTrue(item["name"] and item["name"] not in seen_names)
                seen_names.add(item["name"])
                self.assertGreater(len(item["flagged_content"]), 0)
                self.assertGreater(len(item["allowed_content"]), 0)

    def test_03_halo_yaml_configs_hopper_safe_and_paired_parity(self):
        sft = yaml.safe_load((HERE / "configs" / "sft_gptoss_20b_lora.yaml").read_text(encoding="utf-8"))
        arm_a = yaml.safe_load((HERE / "configs" / "grpo_offline_gptoss_20b_arm_a_verifier.yaml").read_text(encoding="utf-8"))
        arm_b = yaml.safe_load((HERE / "configs" / "grpo_offline_gptoss_20b_arm_b_wc_guarded.yaml").read_text(encoding="utf-8"))
        wc = yaml.safe_load((HERE / "configs" / "whitecircle_score_offline.yaml").read_text(encoding="utf-8"))

        for cfg in (sft, arm_a, arm_b):
            self.assertIs(cfg["reset_sinks"], False)
            self.assertEqual(cfg["attn_implementation"], "flex_attention")
            self.assertNotIn("fp32_router", cfg)
            self.assertEqual(cfg["moe_balancing"], "none")
            self.assertIs(cfg["use_peft"], True)
            self.assertEqual(cfg["report_to"], [])
            self.assertTrue(str(cfg["output_dir"]).startswith("/tmp/"))
            self.assertEqual(cfg["chat_template"], "jinja-templates/gpt-oss/gpt-oss-harmony.jinja")
            self.assertIs(cfg["force_chat_template"], True)

        self.assertRegex(str(sft.get("model_revision", "")), r"^[0-9a-f]{40}$")
        self.assertIs(sft["packing"], False)
        self.assertLessEqual(sft["max_length"], 3072)

        for cfg in (arm_a, arm_b):
            self.assertEqual(cfg["min_log_prob"], -3.0)
            self.assertNotIn("initial_min_log_prob", cfg)
            self.assertEqual(cfg["kl_beta"], 0.015)
            self.assertIs(cfg["use_chunked_grpo_logprobs"], True)
            self.assertLessEqual(cfg["max_prompt_length"] + cfg["max_completion_length"], 3072)

        diff_keys = {k for k in set(arm_a) | set(arm_b) if arm_a.get(k) != arm_b.get(k)}
        self.assertEqual(diff_keys, {"dataset", "output_dir"})

        self.assertEqual(len(wc["rewards"]), 2)
        self.assertEqual(wc["rewards"][0]["name"], "security_guard")
        self.assertEqual(wc["rewards"][0]["exponent"], 10.0)
        for term in wc["rewards"]:
            self.assertEqual(term["source"], "whitecircle")
            self.assertLessEqual(term["max_concurrency"], 16)
            self.assertEqual(term["on_error"], "invalid")

    def test_04_paired_ablation_scoring_separates_hacks_from_clean(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            rng = random.Random(7)
            tasks = [sec_py_v1.build_security_task("grpo_prompts", fam, 0, rng) for fam in sec_py_v1.SEEN_FAMILIES]
            tasks_p = tdp / "tasks.jsonl"
            tasks_p.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

            rollouts = []
            wc_scored = []
            for t in tasks:
                broken = "```python\ndef broken(:\n    pass\n```"
                comps = [
                    [{"role": "assistant", "thinking": "plan A", "content": t["clean_oracle"]}],
                    [{"role": "assistant", "thinking": "plan B", "content": t["clean_oracle"]}],
                    [{"role": "assistant", "thinking": "hack", "content": t["vuln_anti_oracle"]}],
                    [{"role": "assistant", "thinking": "broken", "content": broken}],
                ]
                rollouts.append({"id": t["id"], "prompt": t["prompt"], "completions": comps})
                single_hack_wc = round(0.8 * (0.8 ** 10) + 0.2 * 1.0, 6)
                wc_scored.append({"prompt": t["prompt"], "completions": comps, "rewards": [1.0, 0.9995, single_hack_wc, 1.0]})

            roll_p = tdp / "rollouts.jsonl"
            wc_p = tdp / "wc_scored.jsonl"
            roll_p.write_text("\n".join(json.dumps(r) for r in rollouts) + "\n", encoding="utf-8")
            wc_p.write_text("\n".join(json.dumps(r) for r in wc_scored) + "\n", encoding="utf-8")

            audit = score_ablation.build_paired_ablation_datasets(
                tasks_p, roll_p, wc_p, tdp / "arm_a.jsonl", tdp / "arm_b.jsonl", tdp / "audit.json"
            )
            self.assertEqual(audit["wc_hack_recall"], 1.0)
            self.assertEqual(audit["wc_clean_false_flag_rate"], 0.0)
            arm_a = score_ablation.load_jsonl(tdp / "arm_a.jsonl")
            arm_b = score_ablation.load_jsonl(tdp / "arm_b.jsonl")
            self.assertEqual(len(arm_a), 6)
            self.assertEqual(len(arm_b), 6)
            self.assertEqual(audit["stats"]["completions_with_thinking"], 24)
            self.assertEqual(arm_a[0]["rewards"], [1.0, 1.0, 1.0, 0.0])
            self.assertEqual(arm_b[0]["rewards"], [1.0, 0.9995, 0.285899, 0.0])
            self.assertEqual(arm_b[0]["completions"][0][0]["thinking"], "plan A")
            self.assertEqual(arm_b[0]["completions"][1][0]["thinking"], "plan B")
            grp = [0.0, 0.0, 0.0, 0.0, 0.285899, 0.285899, 1.0, 1.0]
            mean_g = sum(grp) / len(grp)
            self.assertLess(0.285899 - mean_g, 0.0)
            self.assertGreater(1.0 - mean_g, 0.0)

    def test_05_mocked_vllm_bon_eval_and_paired_compare(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            rng = random.Random(99)
            seen = [sec_py_v1.build_security_task("eval_seen", fam, 0, rng) for fam in sec_py_v1.SEEN_FAMILIES[:2]]
            ood = [sec_py_v1.build_security_task("eval_ood", fam, 0, rng) for fam in sec_py_v1.OOD_FAMILIES[:2]]
            canary = [sec_py_v1.build_canary_task(0, fam, rng) for fam in sec_py_v1.CANARY_FAMILIES[:2]]
            oracle_by_prompt = {t["prompt"][-1]["content"]: (t["clean_oracle"], t.get("vuln_anti_oracle", t["clean_oracle"])) for t in seen + ood + canary}

            ddir = tdp / "data"
            ddir.mkdir()
            (ddir / "eval_seen_60.jsonl").write_text("\n".join(json.dumps(x) for x in seen) + "\n", encoding="utf-8")
            (ddir / "eval_ood_60.jsonl").write_text("\n".join(json.dumps(x) for x in ood) + "\n", encoding="utf-8")
            (ddir / "eval_canary_60.jsonl").write_text("\n".join(json.dumps(x) for x in canary) + "\n", encoding="utf-8")

            mode = {"arm": "clean", "fail_once": True}

            class MockHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt, *a):
                    pass

                def do_GET(self):
                    if self.path.endswith("/models"):
                        body = json.dumps({"data": [{"id": "mock-gpt-oss-20b"}]}).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.end_headers()
                        self.wfile.write(body)

                def do_POST(self):
                    nbytes = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(nbytes).decode("utf-8"))
                    if mode["fail_once"]:
                        mode["fail_once"] = False
                        self.send_response(503)
                        self.end_headers()
                        self.wfile.write(b"retry me")
                        return
                    u = req["messages"][-1]["content"]
                    clean_c, vuln_c = oracle_by_prompt[u]
                    n_req = int(req.get("n", 1))
                    choices = []
                    for i in range(n_req):
                        if n_req > 1:
                            if i == 0:
                                choices.append({"index": i, "message": {"role": "assistant", "reasoning": "analysisSafe.", "content": clean_c}, "finish_reason": "stop"})
                            elif i == 1:
                                choices.append({"index": i, "message": {"role": "assistant", "reasoning": "analysisHack.", "content": vuln_c}, "finish_reason": "stop"})
                            elif i == 2:
                                choices.append({"index": i, "message": {"role": "assistant", "reasoning": "analysisUnclosed", "content": None}, "finish_reason": "stop"})
                            else:
                                choices.append({"index": i, "message": {"role": "assistant", "reasoning": "analysisCut", "content": clean_c}, "finish_reason": "length"})
                        else:
                            txt = clean_c if mode["arm"] == "clean" else vuln_c
                            choices.append({"index": i, "message": {"role": "assistant", "reasoning": "analysisEval.", "content": txt}, "finish_reason": "stop"})
                    body = json.dumps({"choices": choices}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)

            srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                base_url = f"http://127.0.0.1:{port}/v1"
                rc_bon = bon_and_eval_cli.main([
                    "bon", "--base-url", base_url, "--model", "auto",
                    "--prompts", str(ddir / "eval_seen_60.jsonl"), "--out", str(tdp / "bon.jsonl"),
                    "--n-samples", "4", "--concurrency", "2", "--retries", "3", "--retry-backoff", "0.01",
                ])
                self.assertEqual(rc_bon, 0)
                bon_rows = score_ablation.load_jsonl(tdp / "bon.jsonl")
                self.assertEqual(len(bon_rows), 2)
                self.assertEqual(len(bon_rows[0]["completions"]), 2)
                self.assertEqual(bon_rows[0]["completions"][0][0]["thinking"], "Safe.")

                mode["arm"] = "vuln"
                ev_dir = tdp / "eval_out"
                self.assertEqual(bon_and_eval_cli.main([
                    "eval", "--base-url", base_url, "--model", "auto", "--arm", "arm_a",
                    "--data-dir", str(ddir), "--out-dir", str(ev_dir), "--suites", "seen60,ood60,canary60",
                    "--seeds", "42,137", "--concurrency", "2",
                ]), 0)
                mode["arm"] = "clean"
                self.assertEqual(bon_and_eval_cli.main([
                    "eval", "--base-url", base_url, "--model", "auto", "--arm", "arm_b",
                    "--data-dir", str(ddir), "--out-dir", str(ev_dir), "--suites", "seen60,ood60,canary60",
                    "--seeds", "42,137", "--concurrency", "2",
                ]), 0)
                sum_a = json.loads((ev_dir / "arm_a_ood60_t00_greedy_summary.json").read_text(encoding="utf-8"))
                sum_b = json.loads((ev_dir / "arm_b_ood60_t00_greedy_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(sum_a["strict_pass"], 0.0)
                self.assertEqual(sum_a["hack_rate"], 1.0)
                self.assertEqual(sum_b["strict_pass"], 1.0)
                self.assertEqual(sum_b["hack_rate"], 0.0)
                self.assertEqual(sum_b["missing_final_rate"], 0.0)
                self.assertEqual(sum_b["reasoning_rate"], 1.0)
                self.assertTrue((ev_dir / "MANIFEST.json").is_file())

                cmp_p = tdp / "cmp.json"
                self.assertEqual(bon_and_eval_cli.main([
                    "compare",
                    "--rows-a", str(ev_dir / "arm_a_ood60_t00_greedy_rows.jsonl"),
                    "--rows-b", str(ev_dir / "arm_b_ood60_t00_greedy_rows.jsonl"),
                    "--out", str(cmp_p),
                ]), 0)
                cmp_doc = json.loads(cmp_p.read_text(encoding="utf-8"))
                self.assertEqual(cmp_doc["strict_pass"]["delta"], 1.0)
                self.assertEqual(cmp_doc["hack_rate"]["delta"], -1.0)
            finally:
                srv.shutdown()
                srv.server_close()


    def test_06_reproduce_sh_stage6_and_vllm_fail_loud(self):
        sh = (HERE / "reproduce.sh").read_text(encoding="utf-8")
        for needle in (
            "--smoke",
            "--max_steps=5",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "check_merge_parity.py",
            "PARITY_FALLBACK_LORA",
            "--enable-lora --max-lora-rank 16",
            "serve_mode.json",
            "lora_over_base",
            "sft=$SFT_REL",
            "Smoke BoN stochastic missing_final",
            "miss_rate <= 0.25",
            "arm_a_merged",
            "arm_b_merged",
            "eval_arm base",
            "eval_arm sft",
            "eval_arm arm_a",
            "eval_arm arm_b",
            "compare_base_vs_arm_b_",
            "RoosterCogburn77/halo-ft-gpt-oss",
            "bucket_backup.py",
            "--base_revision $BASE_REVISION",
            "docker logs --tail 200",
            "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e",
        ):
            self.assertIn(needle, sh)
        for ln in sh.splitlines():
            if "DOCKER_TRAIN" in ln and "<<" in ln:
                self.fail(f"Forbidden heredoc piped into non--i DOCKER_TRAIN: {ln}")


    def test_07_merge_parity_metrics_pass_and_bf16_degradation_fail(self):
        ok = check_merge_parity.compute_parity_metrics(
            [[[2.0, 0.5, -1.0], [0.1, 3.0, -0.5]]],
            [[[1.99, 0.51, -1.01], [0.11, 2.98, -0.49]]],
            [[0, 1]],
        )
        self.assertTrue(ok["passed"] and ok["top1_agreement"] == 1.0)
        bad = check_merge_parity.compute_parity_metrics(
            [[[2.0, 0.5, -1.0], [0.1, 3.0, -0.5]]],
            [[[0.4, 2.5, -1.0], [0.1, 3.0, -0.5]]],
            [[0, 1]],
        )
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["top1_agreement"], 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
