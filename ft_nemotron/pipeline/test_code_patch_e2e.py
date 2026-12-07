"""Full-path local mocked E2E tests for nemotron_code_patch_v1 (zero GPU/API spend)."""

from __future__ import annotations

import http.server
import json
import socketserver
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

PIPE_DIR = Path(__file__).resolve().parent
FT_DIR = PIPE_DIR.parent

from blend_rewards import blend_rewards
from bon_sample import run_bon
from eval_model_cli import main as eval_main
from export_sft import export_sft
from generate_code_patch_data import generate_dataset


class TestCodePatchE2E(unittest.TestCase):
    def test_full_mocked_pipeline(self):
        with tempfile.TemporaryDirectory(prefix="cp_e2e_") as td:
            root = Path(td)
            ds_dir = root / "ds"
            manifest = generate_dataset(ds_dir, suite="e2e", per_band=2, seed=999)
            items = [json.loads(ln) for ln in (ds_dir / "items.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            gold_by_prompt = {it["prompt"]: (it["gold_reasoning"], it["gold_content"]) for it in items}

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt, *args):
                    return

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                    prompt = body["messages"][0]["content"]
                    seed = int(body.get("seed", 0))
                    rc, gc = gold_by_prompt[prompt]
                    content = gc if seed % 2 == 0 else "```python\n# FILE: nonexistent.py\nx = 1\n```"
                    resp = {
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "reasoning": rc, "content": content},
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                base_url = f"http://127.0.0.1:{port}/v1"

                out_g = root / "eval_g"
                rc_g = eval_main([
                    "--base-url", base_url, "--model", "mock",
                    "--data-dir", str(ds_dir), "--data-sha256", manifest["dataset_sha256"],
                    "--temperature", "0.0", "--seeds", "42", "--max-tokens", "6144",
                    "--out-dir", str(out_g),
                ])
                self.assertEqual(rc_g, 0)
                sg = json.loads((out_g / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(sg["overall"]["pass_rate"], 1.0)
                self.assertEqual(sg["overall"]["truncation_rate"], 0.0)
                self.assertEqual(sg["overall"]["total_tokens_le_8192_rate"], 1.0)
                self.assertIn("by_domain", sg)

                out_s = root / "eval_s"
                rc_s = eval_main([
                    "--base-url", base_url, "--model", "mock",
                    "--data-dir", str(ds_dir), "--data-sha256", manifest["dataset_sha256"],
                    "--temperature", "0.7", "--seeds", "42,43", "--max-tokens", "6144",
                    "--baseline-verdicts", str(out_g / "verdicts.jsonl"),
                    "--out-dir", str(out_s),
                ])
                self.assertEqual(rc_s, 0)
                ss = json.loads((out_s / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(ss["overall"]["pass_rate"], 0.5)
                self.assertIn("paired_vs_baseline", ss)

                bon_dir = root / "bon"
                bstats = run_bon(base_url, "mock", ds_dir / "items.jsonl", bon_dir, n_samples=4, max_tokens=6144)
                self.assertEqual(bstats["mixed_groups"], len(items))
                self.assertEqual(bstats["sft_winners"], len(items))

                sft_info = export_sft(ds_dir / "items.jsonl", root / "sft.jsonl")
                self.assertEqual(sft_info["rows"], len(items))

                wc_rows = [json.loads(ln) for ln in (bon_dir / "wc_input_raw.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                scored_lines = []
                for row in wc_rows:
                    kept_comps = row["completions"][1:]
                    wc_scores = [0.8 if i % 2 == 0 else 1.0 for i in range(len(kept_comps))]
                    scored_lines.append(json.dumps({**row, "completions": kept_comps, "rewards": wc_scores}) + "\n")
                wc_scored = root / "wc_scored.jsonl"
                wc_scored.write_text("".join(scored_lines), encoding="utf-8")
                audit = blend_rewards(ds_dir / "items.jsonl", wc_scored, root / "blended.jsonl")
                self.assertEqual(audit["output_rows"], len(items))
                self.assertGreater(audit["exec_pass_completions"], 0)
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_hfjobs_dry_run_and_probe_sh_fail_fast(self):
        proc = subprocess.run(
            [sys.executable, str(FT_DIR / "run_hfjobs_ft_nemotron.py"), "probe"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn('"read_only": true', proc.stdout)
        self.assertIn('"HF_HOME": "/tmp/hf"', proc.stdout)
        self.assertIn("DRY-RUN:", proc.stdout)
        probe_sh = (FT_DIR / "jobs" / "probe.sh").read_text(encoding="utf-8")
        # Polish #2: PARA_SHA & OOD_SHA resolved BEFORE launching vllm serve
        self.assertLess(probe_sh.index("PARA_SHA="), probe_sh.index("vllm serve"))
        self.assertLess(probe_sh.index("OOD_SHA="), probe_sh.index("vllm serve"))
        self.assertIn("--max-tokens 8192", probe_sh)
        cp = subprocess.run([sys.executable, str(FT_DIR / "run_hfjobs_ft_nemotron.py"), "canary_code_v2"], capture_output=True, text=True, check=True)
        self.assertIn('"read_only": true', cp.stdout)
        c3 = subprocess.run([sys.executable, str(FT_DIR / "run_hfjobs_ft_nemotron.py"), "canary_code_v3"], capture_output=True, text=True, check=True)
        self.assertIn('"read_only": true', c3.stdout)
        sh3 = (FT_DIR / "jobs" / "canary_code_v3.sh").read_text(encoding="utf-8")
        self.assertLess(sh3.index("SEEN_SHA="), sh3.index("vllm serve"))
        self.assertLess(sh3.index("UNSEEN_SHA="), sh3.index("vllm serve"))


if __name__ == "__main__":
    unittest.main()
