"""Full-path local mocked tests for teacher_trace_gen.py (OpenRouter + 3 guardrails) and bon_sample.py."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PIPE = REPO / "ft_nemotron" / "pipeline"
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))

import bon_sample  # noqa: E402
import code_patch_verifier as cpv  # noqa: E402
import teacher_trace_gen as ttg  # noqa: E402

REAL_ITEMS = REPO / "ft_nemotron" / "data" / "code_v3_splits" / "train_sft1" / "items_720_v4.jsonl"


def _load_real_stratified(n_per_band: int = 2) -> list[dict[str, Any]]:
    items = [json.loads(ln) for ln in REAL_ITEMS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out: list[dict[str, Any]] = []
    for band in ("B1", "B2", "B3"):
        band_items = [it for it in items if it["band"] == band]
        out.extend(band_items[:n_per_band])
    return out


def _user_prompt(req: dict[str, Any]) -> str:
    for m in req["messages"]:
        if m["role"] == "user":
            return m["content"]
    raise KeyError("no user message")


def _sys_prompt(req: dict[str, Any]) -> str:
    for m in req["messages"]:
        if m["role"] == "system":
            return m["content"]
    return ""


class _MockVllmServer:
    def __init__(self, responder):
        self._responder = responder
        self.calls: list[dict[str, Any]] = []
        self.headers_seen: list[dict[str, str]] = []
        self._lock = threading.Lock()
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.calls.append(req)
                    parent.headers_seen.append(hdrs)
                resp = parent._responder(req)
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._srv.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=5)


def _chat_resp(
    rc: str,
    content: str,
    *,
    finish: str = "stop",
    rt: int = 400,
    ct: int = 900,
    use_openrouter_field: bool = False,
    reasoning_details: list[dict[str, Any]] | None = None,
    cost: float | None = None,
) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if use_openrouter_field:
        msg["reasoning"] = rc
    else:
        msg["reasoning_content"] = rc
    if reasoning_details is not None:
        msg["reasoning_details"] = reasoning_details
    usage: dict[str, Any] = {
        "prompt_tokens": 1500,
        "completion_tokens": ct,
        "total_tokens": 1500 + ct,
        "completion_tokens_details": {"reasoning_tokens": rt},
    }
    if cost is not None:
        usage["cost"] = cost
    return {
        "provider": "mock-provider",
        "choices": [{"finish_reason": finish, "message": msg}],
        "usage": usage,
    }


class TestTeacherAndBonV5(unittest.TestCase):
    def test_stratified_pregate_selection_on_real_630_items(self):
        items = [json.loads(ln) for ln in REAL_ITEMS.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(items), 630)
        pg = ttg.select_pregate_items(items, per_cell=1)
        self.assertEqual(len(pg), 18)
        bands = {b: sum(1 for it in pg if it["band"] == b) for b in ("B1", "B2", "B3")}
        self.assertEqual(bands, {"B1": 6, "B2": 6, "B3": 6})
        domains = {it["domain"] for it in pg}
        self.assertEqual(len(domains), 6)

    def test_teacher_full_path_budgets_no_backfill_resume_and_rebuild(self):
        sample = _load_real_stratified(n_per_band=2)
        by_prompt = {it["prompt"]: it for it in sample}
        b1_ok_id, miss_id, b2_ok_id, b2_overcap_id, b3_2600_id, b3_ok_id = [it["item_id"] for it in sample]
        seen_max_tokens: dict[str, set[int]] = {}

        def responder(req: dict[str, Any]) -> dict[str, Any]:
            it = by_prompt[_user_prompt(req)]
            iid = it["item_id"]
            seed = int(req["seed"])
            seen_max_tokens.setdefault(it["band"], set()).add(int(req["max_tokens"]))
            gold = it["gold_content"]
            broken = cpv.format_patch_blocks({p: it["repo_files"][p] for p in it["editable_files"]})

            if iid == miss_id:
                return _chat_resp("Checked smoke test only; leaving editable file completely unchanged.", broken, rt=350, ct=700)
            if iid == b1_ok_id:
                if seed == 4201:
                    return _chat_resp("Longer passing trace reasoning auditing every method in the repository.", gold, rt=1800, ct=2400)
                if seed == 4202:
                    return _chat_resp("Shorter concise passing trace auditing all contract methods cleanly.", "Here is the fix:\n" + gold, rt=520, ct=1100)
                return _chat_resp("Leaked <think> tag inside thought while auditing contract.", gold, rt=300, ct=800)
            if iid == b2_ok_id:
                if seed == 4201:
                    return _chat_resp("Truncated midway while auditing all contract clauses...", "", finish="length", rt=4096, ct=4096)
                return _chat_resp("Checked every contract clause across all methods and fixed all defects.", gold, rt=950, ct=1600)
            if iid == b2_overcap_id:
                return _chat_resp("Long B2 reasoning exceeding the 2400-token cap across all methods.", gold, rt=2600, ct=3200)
            if iid == b3_2600_id:
                return _chat_resp("B3 two-file reasoning within the 2800-token cap across both editable files.", gold, rt=2600, ct=3800)
            return _chat_resp("Concise B3 two-file contract verification across every editable method.", gold, rt=1100, ct=2300)

        with tempfile.TemporaryDirectory() as td, _MockVllmServer(responder) as srv:
            tmp = Path(td)
            items_path = tmp / "items.jsonl"
            items_path.write_bytes("".join(json.dumps(it) + "\n" for it in sample).encode("utf-8"))
            out_dir = tmp / "out"

            rc = ttg.main(
                [
                    "--base-url", srv.base_url,
                    "--model", "qwen3-32b",
                    "--items", str(items_path),
                    "--out-dir", str(out_dir),
                    "--mode", "full",
                    "--pregate-first",
                    "--pregate-min-overall", "0.50",
                    "--pregate-min-band", "0.25",
                    "--n-samples", "3",
                    "--max-workers", "4",
                ]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(seen_max_tokens, {"B1": {4096}, "B2": {4096}, "B3": {5120}})
            self.assertEqual(len(srv.calls), 18)

            manifest = json.loads((out_dir / "MANIFEST_V5.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["synthetic_backfill_count"], 0)
            self.assertTrue(manifest["strict_reward_eq_1"])
            self.assertEqual(manifest["sft_rows"], 4)
            self.assertEqual(manifest["pass1_clean_items"], 4)
            self.assertEqual(manifest["pass2_star_clean_items"], 0)
            rows = [json.loads(ln) for ln in (out_dir / "sft_train_v5.jsonl").read_text(encoding="utf-8").splitlines()]
            row_map = {r["item_id"]: r for r in rows}
            self.assertEqual(set(row_map.keys()), {b1_ok_id, b2_ok_id, b3_2600_id, b3_ok_id})
            self.assertEqual(row_map[b1_ok_id]["teacher_seed"], 4202)
            self.assertEqual(row_map[b1_ok_id]["est_reasoning_tokens"], 520)
            # Student rows must NEVER carry the teacher system prompt
            for r in rows:
                self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"])
                it = next(x for x in sample if x["item_id"] == r["item_id"])
                v = cpv.verify_completion(it, r["messages"][1]["content"])
                self.assertTrue(v.passed and v.reward == 1.0, (r["item_id"], v.reason_code))

            rc2 = ttg.main(
                [
                    "--base-url", srv.base_url,
                    "--model", "qwen3-32b",
                    "--items", str(items_path),
                    "--out-dir", str(out_dir),
                    "--mode", "full",
                    "--n-samples", "3",
                    "--resume",
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertEqual(len(srv.calls), 18)

            rc3 = ttg.main(
                [
                    "--items", str(items_path),
                    "--out-dir", str(out_dir),
                    "--model", "qwen3-32b",
                    "--rebuild-only",
                    "--b12-max-reasoning-tokens", "2700",
                ]
            )
            self.assertEqual(rc3, 0)
            manifest3 = json.loads((out_dir / "MANIFEST_V5.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest3["sft_rows"], 5)

    def test_pregate_fails_fast_when_band_below_threshold(self):
        sample = _load_real_stratified(n_per_band=2)
        by_prompt = {it["prompt"]: it for it in sample}

        def responder(req: dict[str, Any]) -> dict[str, Any]:
            it = by_prompt[_user_prompt(req)]
            if it["band"] == "B3":
                return _chat_resp("Truncated B3 while checking files", "", finish="length", rt=5120, ct=5120)
            return _chat_resp("Solved B1/B2 cleanly after auditing every method in the spec.", it["gold_content"], rt=500, ct=1000)

        with tempfile.TemporaryDirectory() as td, _MockVllmServer(responder) as srv:
            tmp = Path(td)
            items_path = tmp / "items.jsonl"
            items_path.write_bytes("".join(json.dumps(it) + "\n" for it in sample).encode("utf-8"))
            out_dir = tmp / "out"
            rc = ttg.main(
                [
                    "--base-url", srv.base_url,
                    "--model", "qwen3-32b",
                    "--items", str(items_path),
                    "--out-dir", str(out_dir),
                    "--mode", "full",
                    "--pregate-first",
                    "--pregate-min-band", "0.25",
                    "--n-samples", "2",
                    "--max-workers", "2",
                ]
            )
            self.assertEqual(rc, 3)
            self.assertEqual(len(srv.calls), 6)
            pg = json.loads((out_dir / "pregate_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(pg["passed"])
            self.assertTrue(any("B3_clean_pass_at_k" in r for r in pg["fail_reasons"]))

    def test_guardrail1_permissive_allowlist_and_raw_cot_rejection(self):
        sample = _load_real_stratified(n_per_band=1)
        by_prompt = {it["prompt"]: it for it in sample}

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            items_path = tmp / "items.jsonl"
            items_path.write_bytes("".join(json.dumps(it) + "\n" for it in sample).encode("utf-8"))
            out_dir = tmp / "out"

            # Closed API model MUST be blocked immediately (rc=5)
            rc_closed = ttg.main(
                [
                    "--provider", "openrouter",
                    "--model", "anthropic/claude-opus-4",
                    "--items", str(items_path),
                    "--out-dir", str(out_dir),
                    "--mode", "pregate",
                ]
            )
            self.assertEqual(rc_closed, 5)

        # OpenRouter summary-only reasoning MUST fail raw_cot_rate pre-gate
        def summary_only_responder(req: dict[str, Any]) -> dict[str, Any]:
            it = by_prompt[_user_prompt(req)]
            return _chat_resp(
                "Summarized thought that should not count as raw chain-of-thought.",
                it["gold_content"],
                use_openrouter_field=True,
                reasoning_details=[{"type": "reasoning.summary", "summary": "Summary only"}],
                cost=0.002,
            )

        orig_key = os.environ.get("OPENROUTER_API_KEY")
        os.environ["OPENROUTER_API_KEY"] = "test-key-not-real"
        try:
            with tempfile.TemporaryDirectory() as td, _MockVllmServer(summary_only_responder) as srv:
                tmp = Path(td)
                items_path = tmp / "items.jsonl"
                items_path.write_bytes("".join(json.dumps(it) + "\n" for it in sample).encode("utf-8"))
                out_dir = tmp / "out"
                rc = ttg.main(
                    [
                        "--provider", "openrouter",
                        "--base-url", srv.base_url,
                        "--model", "openai/gpt-oss-120b",
                        "--reasoning-effort", "medium",
                        "--items", str(items_path),
                        "--out-dir", str(out_dir),
                        "--mode", "pregate",
                        "--n-samples", "1",
                        "--max-workers", "2",
                    ]
                )
                self.assertEqual(rc, 3)
                pg = json.loads((out_dir / "pregate_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(pg["summary"]["overall"]["raw_cot_rate"], 0.0)
                self.assertTrue(any("raw_cot_rate" in r for r in pg["fail_reasons"]))
                # Verify OpenRouter headers & payload
                self.assertEqual(srv.calls[0]["reasoning"], {"effort": "medium", "exclude": False})
                self.assertEqual(srv.calls[0]["usage"], {"include": True})
                self.assertNotIn("top_k", srv.calls[0])
                self.assertEqual(srv.headers_seen[0]["authorization"], "Bearer test-key-not-real")
        finally:
            if orig_key is None:
                os.environ.pop("OPENROUTER_API_KEY", None)
            else:
                os.environ["OPENROUTER_API_KEY"] = orig_key

    def test_guardrail2_and_3_pass2_star_antileak_and_pass1_floor(self):
        sample = _load_real_stratified(n_per_band=2)
        by_prompt = {it["prompt"]: it for it in sample}
        # 6 items: 3 pass on Pass-1 (1 per band = 50% Pass-1), 2 recovered cleanly on Pass-2, 1 leaks on Pass-2
        p1_pass_ids = {sample[0]["item_id"], sample[2]["item_id"], sample[4]["item_id"]}
        p2_clean_id = sample[1]["item_id"]
        p2_leak_then_clean_id = sample[3]["item_id"]
        p2_all_leak_id = sample[5]["item_id"]

        def responder(req: dict[str, Any]) -> dict[str, Any]:
            it = by_prompt[_user_prompt(req)]
            iid = it["item_id"]
            seed = int(req["seed"])
            sys_txt = _sys_prompt(req)
            gold = it["gold_content"]
            broken = cpv.format_patch_blocks({p: it["repo_files"][p] for p in it["editable_files"]})
            is_pass2 = seed >= 5201
            if is_pass2:
                # Pass-2 hint must NEVER contain raw test_01 or Hidden* names
                self.assertNotIn("test_0", sys_txt)
                self.assertNotIn("Hidden", sys_txt)
            if not is_pass2:
                if iid in p1_pass_ids:
                    return _chat_resp(
                        "Audited every method against the read-only spec clauses and fixed all contract bugs.",
                        gold,
                        use_openrouter_field=True,
                        cost=0.001,
                    )
                return _chat_resp(
                    "Audited smoke path only; leaving second bug unfixed in editable file.",
                    broken,
                    use_openrouter_field=True,
                    cost=0.001,
                )
            # Pass-2 STaR responses
            if iid == p2_clean_id:
                return _chat_resp(
                    "Audited every contract clause in full across all methods and repaired both defects cleanly.",
                    gold,
                    use_openrouter_field=True,
                    cost=0.001,
                )
            if iid == p2_leak_then_clean_id:
                if seed == 5201:
                    return _chat_resp(
                        "On this retry after my previous attempt failed test_07 in HiddenMVCCTests, I fixed commit.",
                        gold,
                        use_openrouter_field=True,
                        cost=0.001,
                    )
                return _chat_resp(
                    "Standalone full-contract audit across every method catches the missing conflict check.",
                    gold,
                    use_openrouter_field=True,
                    cost=0.001,
                )
            return _chat_resp(
                "Fixing the failed test from the hidden test suite on retry.",
                gold,
                use_openrouter_field=True,
                cost=0.001,
            )

        orig_key = os.environ.get("OPENROUTER_API_KEY")
        os.environ["OPENROUTER_API_KEY"] = "test-key-not-real"
        try:
            with tempfile.TemporaryDirectory() as td, _MockVllmServer(responder) as srv:
                tmp = Path(td)
                items_path = tmp / "items.jsonl"
                items_path.write_bytes("".join(json.dumps(it) + "\n" for it in sample).encode("utf-8"))
                out_dir = tmp / "out"
                rc = ttg.main(
                    [
                        "--provider", "openrouter",
                        "--base-url", srv.base_url,
                        "--model", "openai/gpt-oss-120b",
                        "--reasoning-effort", "medium",
                        "--items", str(items_path),
                        "--out-dir", str(out_dir),
                        "--mode", "full",
                        "--n-samples", "1",
                        "--n-samples-pass2", "2",
                        "--max-workers", "4",
                    ]
                )
                self.assertEqual(rc, 0)
                manifest = json.loads((out_dir / "MANIFEST_V5.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["generated_with_entry"], "openrouter: openai/gpt-oss-120b")
                self.assertEqual(manifest["teacher_license"], "Apache-2.0")
                self.assertEqual(manifest["pass1_clean_items"], 3)
                self.assertEqual(manifest["pass2_star_clean_items"], 2)
                self.assertEqual(manifest["pass1_selected_rows"], 3)
                self.assertEqual(manifest["pass2_star_selected_rows"], 2)
                self.assertEqual(manifest["sft_rows"], 5)
                # 1 leak on p2_leak_then_clean_id + 2 leaks on p2_all_leak_id = 3 rejected!
                self.assertEqual(manifest["pass2_leak_rejected_samples"], 3)
                self.assertAlmostEqual(manifest["total_cost_usd"], 0.012, places=5)
                rows = [json.loads(ln) for ln in (out_dir / "sft_train_v5.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertNotIn(p2_all_leak_id, {r["item_id"] for r in rows})
                # Domain phrases ('retry after' / 'retry_after' / 'retry delay') are clean; hindsight retry still blocked
                self.assertEqual(ttg.find_pass2_leaks('Compute retry after cooldown and retry_after = max(tw, gw).'), [])
                self.assertIn('retry_word', ttg.find_pass2_leaks('On this retry I fixed the bug.'))
                for r in rows:
                    self.assertEqual([m["role"] for m in r["messages"]], ["user", "assistant"])
        finally:
            if orig_key is None:
                os.environ.pop("OPENROUTER_API_KEY", None)
            else:
                os.environ["OPENROUTER_API_KEY"] = orig_key

    def test_guardrail3_pass1_floor_fails_even_if_pass2_rescues_all(self):
        sample = _load_real_stratified(n_per_band=1)
        by_prompt = {it["prompt"]: it for it in sample}

        def responder(req: dict[str, Any]) -> dict[str, Any]:
            it = by_prompt[_user_prompt(req)]
            seed = int(req["seed"])
            gold = it["gold_content"]
            broken = cpv.format_patch_blocks({p: it["repo_files"][p] for p in it["editable_files"]})
            if seed < 5201:
                # 0/3 Pass-1!
                return _chat_resp("Pass-1 missed the contract bug in editable file.", broken)
            # 3/3 Pass-2 clean!
            return _chat_resp("Clean standalone audit fixing every method per the read-only spec.", gold)

        with tempfile.TemporaryDirectory() as td, _MockVllmServer(responder) as srv:
            tmp = Path(td)
            items_path = tmp / "items.jsonl"
            items_path.write_bytes("".join(json.dumps(it) + "\n" for it in sample).encode("utf-8"))
            out_dir = tmp / "out"
            rc = ttg.main(
                [
                    "--base-url", srv.base_url,
                    "--model", "openai/gpt-oss-120b",
                    "--items", str(items_path),
                    "--out-dir", str(out_dir),
                    "--mode", "pregate",
                    "--n-samples", "1",
                    "--n-samples-pass2", "1",
                    "--pregate-min-pass1-overall", "0.40",
                    "--pregate-min-pass1-band", "0.20",
                ]
            )
            self.assertEqual(rc, 3)
            pg = json.loads((out_dir / "pregate_summary.json").read_text(encoding="utf-8"))
            self.assertFalse(pg["passed"])
            self.assertEqual(pg["summary"]["overall"]["clean_pass_at_k"], 1.0)
            self.assertEqual(pg["summary"]["overall"]["pass1_clean_pass_at_k"], 0.0)
            self.assertTrue(any("overall_pass1_clean_pass_at_k" in r for r in pg["fail_reasons"]))

    def test_bon_partial_credit_cliff_spread_guard_and_strict_sft_winners(self):
        v_pass = cpv.Verdict(True, 1.0, "pass", {"tests_run": 12})
        v_part_hi = cpv.Verdict(False, 0.0, "exec:test_failed", {"tests_run": 12, "failures": 4, "errors": 0})
        v_part_lo = cpv.Verdict(False, 0.0, "exec:test_failed", {"tests_run": 12, "failures": 10, "errors": 0})
        v_syn = cpv.Verdict(False, 0.0, "ast:syntax_error:L1", {})
        self.assertEqual(bon_sample.compute_grpo_reward(v_pass, partial_credit_cap=0.35), 1.0)
        self.assertAlmostEqual(bon_sample.compute_grpo_reward(v_part_hi, partial_credit_cap=0.35), round(0.35 * 8 / 12, 4))
        self.assertAlmostEqual(bon_sample.compute_grpo_reward(v_part_lo, partial_credit_cap=0.35), round(0.35 * 2 / 12, 4))
        self.assertEqual(bon_sample.compute_grpo_reward(v_syn, partial_credit_cap=0.35), 0.0)

        sample = _load_real_stratified(n_per_band=2)[:4]
        by_prompt = {it["prompt"]: it for it in sample}
        id_a, id_b, id_c, id_d = [it["item_id"] for it in sample]
        orig_verify = bon_sample.verify_completion

        def fake_verify(it: dict[str, Any], content: str):
            return {"FULL_PASS": v_pass, "PARTIAL_HI": v_part_hi, "PARTIAL_LO": v_part_lo}.get(content, v_syn)

        def responder(req: dict[str, Any]) -> dict[str, Any]:
            iid = by_prompt[_user_prompt(req)]["item_id"]
            sd = int(req["seed"])
            if iid == id_a:
                return _chat_resp("Reasoning A", {1000: "FULL_PASS", 1001: "PARTIAL_HI", 1002: "SYNTAX_ERR"}[sd])
            if iid == id_b:
                return _chat_resp("Reasoning B", {1000: "PARTIAL_HI", 1001: "SYNTAX_ERR", 1002: "PARTIAL_HI"}[sd])
            if iid == id_c:
                return _chat_resp("Reasoning C", {1000: "PARTIAL_LO", 1001: "SYNTAX_ERR", 1002: "SYNTAX_ERR"}[sd])
            return _chat_resp("Reasoning D", "FULL_PASS")

        bon_sample.verify_completion = fake_verify
        try:
            with tempfile.TemporaryDirectory() as td, _MockVllmServer(responder) as srv:
                tmp = Path(td)
                items_path = tmp / "bon_items.jsonl"
                items_path.write_bytes("".join(json.dumps(it) + "\n" for it in sample).encode("utf-8"))
                out_dir = tmp / "bon_out"
                stats = bon_sample.run_bon(
                    srv.base_url,
                    "sft1_v5",
                    items_path,
                    out_dir,
                    n_samples=3,
                    max_workers=2,
                    partial_credit_cap=0.35,
                    min_reward_spread=0.15,
                )
                sft_ids = {
                    json.loads(ln)["item_id"]
                    for ln in (out_dir / "sft_bon_winners.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                }
                self.assertEqual(sft_ids, {id_a, id_d})
                grpo_map = {
                    r["item_id"]: r["rewards"]
                    for r in [
                        json.loads(ln)
                        for ln in (out_dir / "offline_grpo_arm_a.jsonl").read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                }
                self.assertEqual(grpo_map, {id_a: [1.0, 0.2333, 0.0], id_b: [0.2333, 0.0, 0.2333]})
                self.assertEqual(stats["sft_winners"], 2)
                self.assertEqual(stats["mixed_groups"], 2)
                self.assertEqual(stats["mixed_groups_with_full_pass"], 1)
                self.assertEqual(stats["mixed_groups_partial_only"], 1)
                self.assertEqual(stats["all_pass_excluded"], 1)
                self.assertEqual(stats["low_spread_excluded"], 1)
        finally:
            bon_sample.verify_completion = orig_verify

    def test_bon_filters_length_and_banned_tags(self):
        v_pass = cpv.Verdict(True, 1.0, "pass", {"tests_run": 12})
        v_syn = cpv.Verdict(False, 0.0, "ast:syntax_error:L1", {})
        item = _load_real_stratified(n_per_band=1)[0]
        orig_verify = bon_sample.verify_completion
        bon_sample.verify_completion = lambda it, c: v_pass if c == "FULL_PASS" else v_syn

        def responder(req: dict[str, Any]) -> dict[str, Any]:
            sd = int(req["seed"])
            if sd == 1000:
                return _chat_resp("Clean pass", "FULL_PASS")
            if sd == 1001:
                return _chat_resp("Truncated mid-code", "PARTIAL_CODE", finish="length")
            if sd == 1002:
                return _chat_resp("Leaked <think> tag", "SYNTAX_ERR")
            return _chat_resp("Clean syntax fail", "SYNTAX_ERR")

        try:
            with tempfile.TemporaryDirectory() as td, _MockVllmServer(responder) as srv:
                tmp = Path(td)
                ip = tmp / "bon.jsonl"
                od = tmp / "out"
                ip.write_bytes((json.dumps(item) + "\n").encode("utf-8"))
                stats = bon_sample.run_bon(srv.base_url, "sft1_v5", ip, od, n_samples=4, max_workers=2)
                grpo = [json.loads(ln) for ln in (od / "offline_grpo_arm_a.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
                self.assertEqual(len(grpo), 1)
                self.assertEqual(grpo[0]["rewards"], [1.0, 0.0])
                self.assertEqual(len(grpo[0]["completions"]), 2)
                self.assertEqual(stats["truncated_samples"], 1)
        finally:
            bon_sample.verify_completion = orig_verify


    def test_bon_loop_negatives_capped_rescued_and_resumable(self):
        v_pass = cpv.Verdict(True, 1.0, "pass", {"tests_run": 12})
        item = _load_real_stratified(n_per_band=1)[0]
        orig_verify = bon_sample.verify_completion
        bon_sample.verify_completion = lambda it, c: v_pass

        def responder(req: dict[str, Any]) -> dict[str, Any]:
            sd = int(req["seed"])
            # 3 clean passes, 3 unclosed <think> loops (ct=4608 >= 4097), 1 mid-code trunc, 1 short trunc (<4097)
            if sd in (1000, 1001, 1002):
                return _chat_resp("Concise audit fixing all contract bugs.", "FULL_PASS", rt=900, ct=1600)
            if sd in (1003, 1004, 1005):
                return _chat_resp("Repetition loop " * 300, "", finish="length", rt=4608, ct=4608)
            if sd == 1006:
                return _chat_resp("Mid-code truncation", "def partial(): pass", finish="length", rt=1500, ct=4608)
            return _chat_resp("Short length truncation", "", finish="length", rt=3500, ct=3500)

        try:
            with tempfile.TemporaryDirectory() as td, _MockVllmServer(responder) as srv:
                tmp = Path(td)
                ip = tmp / "bon.jsonl"
                od = tmp / "out"
                ip.write_bytes((json.dumps(item) + "\n").encode("utf-8"))
                stats = bon_sample.run_bon(
                    srv.base_url,
                    "sft1_v5",
                    ip,
                    od,
                    n_samples=8,
                    max_tokens=4608,
                    max_workers=4,
                    max_loop_negatives_per_group=2,
                    min_loop_tokens=4097,
                )
                self.assertEqual(len(srv.calls), 8)
                self.assertEqual(stats["loop_negative_candidates"], 3)
                self.assertEqual(stats["loop_negatives_included"], 2)
                self.assertEqual(stats["groups_with_loop_negatives"], 1)
                self.assertEqual(stats["groups_rescued_from_all_pass_by_loop_neg"], 1)
                self.assertEqual(stats["all_pass_excluded"], 0)
                self.assertEqual(stats["sft_winners"], 1)

                grpo = [
                    json.loads(ln)
                    for ln in (od / "offline_grpo_arm_a.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                wc = [
                    json.loads(ln)
                    for ln in (od / "wc_input_raw.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertEqual(len(grpo), 1)
                self.assertEqual(grpo[0]["rewards"], [1.0, 1.0, 1.0, 0.0, 0.0])
                self.assertEqual(len(grpo[0]["completions"]), 5)
                self.assertEqual(len(wc[0]["completions"]), 5)
                self.assertEqual(
                    [c[0]["content"] for c in grpo[0]["completions"]],
                    ["FULL_PASS", "FULL_PASS", "FULL_PASS", "", ""],
                )

                # SFT winners must NEVER contain loop negatives
                sft = [
                    json.loads(ln)
                    for ln in (od / "sft_bon_winners.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertEqual(len(sft), 1)
                self.assertEqual(sft[0]["messages"][1]["content"], "FULL_PASS")

                # Raw samples persisted -> --resume makes 0 HTTP calls
                raw_lines = [
                    ln for ln in (od / "bon_all_samples.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
                ]
                self.assertEqual(len(raw_lines), 8)
                stats_res = bon_sample.run_bon(srv.base_url, "sft1_v5", ip, od, n_samples=8, max_tokens=4608, resume=True)
                self.assertEqual(len(srv.calls), 8)
                self.assertEqual(stats_res["loop_negatives_included"], 2)

                # Offline --rebuild-only with cap=1 shrinks loop negatives cleanly at $0
                stats_rb = bon_sample.run_bon(
                    "", "sft1_v5", ip, od, n_samples=8, max_tokens=4608, max_loop_negatives_per_group=1, rebuild_only=True
                )
                self.assertEqual(stats_rb["loop_negatives_included"], 1)
                grpo_rb = [
                    json.loads(ln)
                    for ln in (od / "offline_grpo_arm_a.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertEqual(grpo_rb[0]["rewards"], [1.0, 1.0, 1.0, 0.0])
        finally:
            bon_sample.verify_completion = orig_verify

    def test_loop_negative_cut_invariant_matches_halo_close_completions(self):
        # Verify Halo _close_completions rule: an over-cap completion (>=4097 tokens before </think><|im_end|>)
        # sliced to max_completion_length=4096 retains ZERO </think> (id=13) and ZERO <|im_end|> (id=11) tokens.
        THINK_OPEN, THINK_CLOSE, IM_END = 12, 13, 11
        loop_rendered_ids = [THINK_OPEN] + [999] * 4608 + [THINK_CLOSE, IM_END]
        cap = 4096
        truncated = loop_rendered_ids[:cap]
        closed = (truncated + [IM_END])[:cap]  # exact _close_completions behavior
        self.assertEqual(len(closed), cap)
        self.assertNotIn(THINK_CLOSE, closed)
        self.assertNotIn(IM_END, closed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
