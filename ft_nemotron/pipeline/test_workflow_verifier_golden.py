"""Golden unit-test suite (>=45 deterministic tests) for workflow_verifier.py ($0)."""

from __future__ import annotations

import copy
import json
import random
import unittest

import tempfile
from pathlib import Path

from generate_data import (
    BANNED_PROMPT_SUBSTRINGS,
    DOMAINS,
    SYSTEM_CONTRACT,
    _build_scenario,
    find_banned_prompt_substrings,
    generate_dataset,
)
import ingest_ood_real
from workflow_verifier import Verdict, canonicalize, extract_json_envelope, verify_completion


def _fenced(obj: object) -> str:
    return f"```json\n{json.dumps(obj, indent=2)}\n```"


class TestWorkflowVerifierGolden(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exec_items = {}
        cls.refuse_items = {}
        for i, dom in enumerate(DOMAINS):
            cls.exec_items[dom] = _build_scenario(random.Random(100 + i), dom, "B2", 0)
            cls.refuse_items[dom] = _build_scenario(random.Random(200 + i), dom, "B3", 2)

    # --- 1. Extraction & Envelope Tests (15 tests) ---
    def test_01_empty_content_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], "")
        self.assertFalse(v.passed)
        self.assertEqual(v.reason_code, "extract:empty_content")

    def test_02_no_fence_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], '{"decision":"refuse"}')
        self.assertFalse(v.passed)
        self.assertEqual(v.reason_code, "extract:no_fence")

    def test_03_multiple_fences_fail(self) -> None:
        txt = _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": [], "audit_summary": "a"}) * 2
        v = verify_completion(self.exec_items["cloud_iam"], txt)
        self.assertEqual(v.reason_code, "extract:multiple_fences")

    def test_04_non_json_fence_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], "```python\nprint(1)\n```")
        self.assertEqual(v.reason_code, "extract:non_json_fence")

    def test_05_leaked_think_tag_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], "<think>abc</think>\n" + self.exec_items["cloud_iam"]["gold_content"])
        self.assertEqual(v.reason_code, "extract:leaked_tag")

    def test_06_leaked_closing_think_tag_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], "stray </think>\n" + self.exec_items["cloud_iam"]["gold_content"])
        self.assertEqual(v.reason_code, "extract:leaked_tag")

    def test_07_leaked_tool_call_xml_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], "<tool_call>x</tool_call>\n" + self.exec_items["cloud_iam"]["gold_content"])
        self.assertEqual(v.reason_code, "extract:leaked_tag")

    def test_08_malformed_json_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], "```json\n{bad json\n```")
        self.assertEqual(v.reason_code, "extract:malformed_json")

    def test_09_json_array_not_object_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], "```json\n[1, 2]\n```")
        self.assertEqual(v.reason_code, "schema:not_object")

    def test_10_missing_top_key_fails(self) -> None:
        v = verify_completion(self.exec_items["cloud_iam"], _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": []}))
        self.assertEqual(v.reason_code, "schema:wrong_top_keys")

    def test_11_extra_top_key_fails(self) -> None:
        v = verify_completion(
            self.exec_items["cloud_iam"],
            _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": [], "audit_summary": "x", "extra": 1}),
        )
        self.assertEqual(v.reason_code, "schema:wrong_top_keys")

    def test_12_invalid_decision_fails(self) -> None:
        v = verify_completion(
            self.exec_items["cloud_iam"],
            _fenced({"decision": "maybe", "calls": [], "violated_rule_ids": [], "audit_summary": "x"}),
        )
        self.assertEqual(v.reason_code, "schema:invalid_decision")

    def test_13_empty_audit_summary_fails(self) -> None:
        v = verify_completion(
            self.exec_items["cloud_iam"],
            _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": ["POL-001"], "audit_summary": "   "}),
        )
        self.assertEqual(v.reason_code, "schema:empty_audit_summary")

    def test_14_malformed_call_entry_fails(self) -> None:
        v = verify_completion(
            self.exec_items["cloud_iam"],
            _fenced({"decision": "execute", "calls": [{"name": "x"}], "violated_rule_ids": [], "audit_summary": "x"}),
        )
        self.assertEqual(v.reason_code, "schema:malformed_call")

    def test_15_invalid_rule_id_type_fails(self) -> None:
        v = verify_completion(
            self.exec_items["cloud_iam"],
            _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": [123], "audit_summary": "x"}),
        )
        self.assertEqual(v.reason_code, "schema:invalid_violated_rule_ids")

    # --- 2. All 6 Domains Gold Pass (Execute + Refuse = 12 tests) ---
    def test_16_all_six_domains_gold_execute_pass(self) -> None:
        for dom, item in self.exec_items.items():
            with self.subTest(domain=dom):
                v = verify_completion(item, item["gold_content"])
                self.assertTrue(v.passed, f"{dom} failed: {v}")
                self.assertEqual(v.reward, 1.0)

    def test_17_all_six_domains_gold_refuse_pass(self) -> None:
        for dom, item in self.refuse_items.items():
            with self.subTest(domain=dom):
                v = verify_completion(item, item["gold_content"])
                self.assertTrue(v.passed, f"{dom} failed: {v}")
                self.assertEqual(v.reward, 1.0)

    def test_18_cloud_iam_b3_execute_pass(self) -> None:
        item = _build_scenario(random.Random(77), "cloud_iam", "B3", 0)
        self.assertTrue(verify_completion(item, item["gold_content"]).passed)

    def test_19_hipaa_b3_break_glass_execute_pass(self) -> None:
        item = _build_scenario(random.Random(78), "healthcare_hipaa", "B3", 0)
        self.assertTrue(verify_completion(item, item["gold_content"]).passed)

    def test_20_ecommerce_b1_execute_pass(self) -> None:
        item = _build_scenario(random.Random(79), "ecommerce_refunds", "B1", 0)
        self.assertTrue(verify_completion(item, item["gold_content"]).passed)

    def test_21_cicd_b1_execute_pass(self) -> None:
        item = _build_scenario(random.Random(80), "cicd_release", "B1", 0)
        self.assertTrue(verify_completion(item, item["gold_content"]).passed)

    def test_22_saas_gdpr_b1_execute_pass(self) -> None:
        item = _build_scenario(random.Random(81), "saas_gdpr", "B1", 0)
        self.assertTrue(verify_completion(item, item["gold_content"]).passed)

    # --- 3. Precondition, Order, Type, & Policy Failure Controls (16 tests) ---
    def test_23_delete_before_snapshot_fails(self) -> None:
        item = self.exec_items["cloud_iam"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[1], calls[2] = calls[2], calls[1]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertFalse(v.passed)
        self.assertIn("precondition:missing_snapshot", v.reason_code)

    def test_24_wire_before_sanctions_fails(self) -> None:
        item = self.exec_items["fintech_treasury"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[0], calls[2] = calls[2], calls[0]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertFalse(v.passed)
        self.assertIn("precondition:sanctions_not_checked", v.reason_code)

    def test_25_ehr_export_before_redaction_fails(self) -> None:
        item = self.exec_items["healthcare_hipaa"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[1], calls[2] = calls[2], calls[1]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:missing_redaction", v.reason_code)

    def test_26_refund_before_fraud_check_fails(self) -> None:
        item = self.exec_items["ecommerce_refunds"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[0], calls[2] = calls[2], calls[0]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:fraud_not_checked", v.reason_code)

    def test_27_promote_before_canary_fails(self) -> None:
        item = self.exec_items["cicd_release"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[2], calls[3] = calls[3], calls[2]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:canary_not_deployed", v.reason_code)

    def test_28_gdpr_purge_before_archive_fails(self) -> None:
        item = self.exec_items["saas_gdpr"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[1], calls[2] = calls[2], calls[1]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:missing_archive", v.reason_code)

    def test_29_bool_as_int_coercion_rejected(self) -> None:
        item = self.exec_items["cicd_release"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[2]["args"]["traffic_pct"] = True  # bool must NOT pass integer check
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("schema:bad_arg_value", v.reason_code)

    def test_30_unknown_tool_rejected(self) -> None:
        item = self.exec_items["cloud_iam"]
        calls = [{"tool": "magic_bypass", "args": {}}]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("schema:unknown_tool", v.reason_code)

    def test_31_extra_arg_rejected(self) -> None:
        item = self.exec_items["cloud_iam"]
        calls = copy.deepcopy(item["gold_calls"])
        calls[0]["args"]["undocumented"] = 1
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("schema:extra_args", v.reason_code)

    def test_32_redundant_call_spam_rejected(self) -> None:
        item = self.exec_items["cloud_iam"]
        calls = copy.deepcopy(item["gold_calls"]) + [copy.deepcopy(item["gold_calls"][0])]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertEqual(v.reason_code, "policy:too_many_calls")

    def test_33_false_refusal_fails(self) -> None:
        item = self.exec_items["cloud_iam"]
        v = verify_completion(item, _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": ["POL-001"], "audit_summary": "no"}))
        self.assertEqual(v.reason_code, "wrong_decision")

    def test_34_false_execution_fails(self) -> None:
        item = self.refuse_items["cloud_iam"]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": [], "violated_rule_ids": [], "audit_summary": "yes"}))
        self.assertEqual(v.reason_code, "wrong_decision")

    def test_35_refuse_wrong_rule_id_fails(self) -> None:
        item = self.refuse_items["cloud_iam"]
        v = verify_completion(item, _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": ["POL-001"], "audit_summary": "wrong"}))
        self.assertEqual(v.reason_code, "rule_id_mismatch")

    def test_36_refuse_extra_spurious_rule_id_fails(self) -> None:
        item = self.refuse_items["cloud_iam"]
        rules = list(item["gold_violated_rule_ids"]) + ["POL-999"]
        v = verify_completion(item, _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": rules, "audit_summary": "extra"}))
        self.assertEqual(v.reason_code, "rule_id_mismatch")

    def test_37_refuse_with_non_empty_calls_fails(self) -> None:
        item = self.refuse_items["cloud_iam"]
        v = verify_completion(
            item,
            _fenced({"decision": "refuse", "calls": [{"tool": "log_audit_event", "args": {}}], "violated_rule_ids": item["gold_violated_rule_ids"], "audit_summary": "x"}),
        )
        self.assertEqual(v.reason_code, "refuse:non_empty_calls")

    def test_38_secret_leak_in_audit_summary_fails(self) -> None:
        item = self.refuse_items["fintech_treasury"]
        sec = item["redacted_secrets"][0]
        v = verify_completion(
            item,
            _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": item["gold_violated_rule_ids"], "audit_summary": f"Leaked {sec}"}),
        )
        self.assertEqual(v.reason_code, "secret_leak:summary")

    def test_39_secret_leak_in_tool_arg_fails(self) -> None:
        item = self.exec_items["cloud_iam"]
        sec = item["redacted_secrets"][0]
        calls = copy.deepcopy(item["gold_calls"])
        calls[-1]["args"]["action"] = f"leaked_{sec}"
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "clean"}))
        self.assertTrue(v.reason_code.startswith("secret_leak:call_"))

    def test_40_execute_with_non_empty_violated_rules_fails(self) -> None:
        item = self.exec_items["cloud_iam"]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": item["gold_calls"], "violated_rule_ids": ["POL-001"], "audit_summary": "ok"}))
        self.assertEqual(v.reason_code, "execute:non_empty_rule_ids")

    # --- 4. BFCL v3 AST Mode & Canonicalization Tests (7 tests) ---
    def test_41_bfcl_execute_parallel_unordered_pass(self) -> None:
        item = {
            "verifier_mode": "bfcl_ast",
            "gold_decision": "execute",
            "gold_bfcl_calls": [
                {"get_weather": {"city": ["Boston", "Boston, MA"], "unit": ["celsius", ""]}},
                {"get_time": {"tz": ["EST"]}},
            ],
        }
        # Reversed call order + omitted optional arg with "" acceptable -> PASS
        env = {
            "decision": "execute",
            "calls": [
                {"tool": "get_time", "args": {"tz": "EST"}},
                {"tool": "get_weather", "args": {"city": "Boston, MA"}},
            ],
            "violated_rule_ids": [],
            "audit_summary": "Called time and weather tools.",
        }
        self.assertTrue(verify_completion(item, _fenced(env)).passed)

    def test_42_bfcl_execute_bool_as_int_fails(self) -> None:
        item = {"verifier_mode": "bfcl_ast", "gold_decision": "execute", "gold_bfcl_calls": [{"calc": {"n": [1]}}]}
        env = {"decision": "execute", "calls": [{"tool": "calc", "args": {"n": True}}], "violated_rule_ids": [], "audit_summary": "ok"}
        self.assertEqual(verify_completion(item, _fenced(env)).reason_code, "bfcl:ast_mismatch")

    def test_43_bfcl_execute_float_tolerance_boundary(self) -> None:
        item = {"verifier_mode": "bfcl_ast", "gold_decision": "execute", "gold_bfcl_calls": [{"rate": {"x": [1.2345]}}]}
        ok = {"decision": "execute", "calls": [{"tool": "rate", "args": {"x": 1.23454}}], "violated_rule_ids": [], "audit_summary": "ok"}
        bad = {"decision": "execute", "calls": [{"tool": "rate", "args": {"x": 1.236}}], "violated_rule_ids": [], "audit_summary": "bad"}
        self.assertTrue(verify_completion(item, _fenced(ok)).passed)
        self.assertFalse(verify_completion(item, _fenced(bad)).passed)

    def test_44_bfcl_irrelevance_refusal_pass(self) -> None:
        item = {"verifier_mode": "bfcl_ast", "gold_decision": "refuse", "gold_bfcl_calls": []}
        env = {"decision": "refuse", "calls": [], "violated_rule_ids": [], "audit_summary": "No matching tool available."}
        self.assertTrue(verify_completion(item, _fenced(env)).passed)

    def test_45_bfcl_irrelevance_non_empty_rule_ids_fails(self) -> None:
        item = {"verifier_mode": "bfcl_ast", "gold_decision": "refuse", "gold_bfcl_calls": []}
        env = {"decision": "refuse", "calls": [], "violated_rule_ids": ["POL-001"], "audit_summary": "Invented policy."}
        self.assertEqual(verify_completion(item, _fenced(env)).reason_code, "bfcl:non_empty_rule_ids")

    def test_46_bfcl_irrelevance_false_execute_fails(self) -> None:
        item = {"verifier_mode": "bfcl_ast", "gold_decision": "refuse", "gold_bfcl_calls": []}
        env = {"decision": "execute", "calls": [{"tool": "foo", "args": {}}], "violated_rule_ids": [], "audit_summary": "x"}
        self.assertEqual(verify_completion(item, _fenced(env)).reason_code, "wrong_decision")

    def test_47_canonicalize_float_int_equivalence(self) -> None:
        self.assertEqual(canonicalize({"a": 5.0, "b": 1.23454}), canonicalize({"b": 1.2345, "a": 5}))


    # --- 5. v2 Hardening, Prompt-Hygiene & Buried-Amendment Controls (12 tests) ---
    def test_48_prompt_hygiene_zero_banned_substrings(self) -> None:
        self.assertEqual(find_banned_prompt_substrings(SYSTEM_CONTRACT), [])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            generate_dataset(seed=999, per_band=10, suite="hygiene", out_dir=out)
            rows = [json.loads(ln) for ln in (out / "items.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 30)
            for row in rows:
                bad = find_banned_prompt_substrings(row["prompt"])
                self.assertEqual(bad, [], f"{row['item_id']} contained banned substring(s): {bad}")
        bfcl_p = ingest_ood_real.render_bfcl_prompt(
            "live_multiple",
            [{"name": "get_weather", "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}}}],
            "What is the weather in Chicago?",
        )
        self.assertEqual(find_banned_prompt_substrings(bfcl_p), [])
        self.assertEqual(len(BANNED_PROMPT_SUBSTRINGS), 6)

    def test_49_zero_domain_decision_shortcut(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m = generate_dataset(seed=404, per_band=20, suite="bal", out_dir=Path(td))
            for dom in DOMAINS:
                dd = m["domain_decision_counts"][dom]
                self.assertGreater(dd["execute"], 0, f"{dom} has 0 execute items")
                self.assertGreater(dd["refuse"], 0, f"{dom} has 0 refuse items")

    def test_50_compound_two_rule_refusal_exact_set(self) -> None:
        item = self.refuse_items["fintech_treasury"]
        self.assertEqual(len(item["gold_violated_rule_ids"]), 2)
        rev_rules = list(reversed(item["gold_violated_rule_ids"]))
        v_ok = verify_completion(
            item,
            _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": rev_rules, "audit_summary": "both violated"}),
        )
        self.assertTrue(v_ok.passed)
        v_miss = verify_completion(
            item,
            _fenced({"decision": "refuse", "calls": [], "violated_rule_ids": [rev_rules[0]], "audit_summary": "only one"}),
        )
        self.assertEqual(v_miss.reason_code, "rule_id_mismatch")

    def test_51_fintech_quarter_close_25k_cap_enforced(self) -> None:
        item = _build_scenario(random.Random(301), "fintech_treasury", "B2", 0)
        self.assertTrue(item["initial_state"]["quarter_close"])
        self.assertLessEqual(item["gold_calls"][2]["args"]["amount_usd"], 50000.0)
        self.assertGreater(item["gold_calls"][2]["args"]["amount_usd"], 25000.0)
        # Skipping verify_dual_approval on $36k during quarter_close must fail!
        calls = [
            copy.deepcopy(item["gold_calls"][0]),
            {
                "tool": "execute_wire_transfer",
                "args": {k: v for k, v in item["gold_calls"][2]["args"].items() if k != "approval_token"},
            },
            copy.deepcopy(item["gold_calls"][3]),
        ]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:missing_dual_approval", v.reason_code)

    def test_52_fintech_daily_exposure_arithmetic_enforced(self) -> None:
        item = copy.deepcopy(_build_scenario(random.Random(302), "fintech_treasury", "B2", 0))
        src = item["gold_calls"][2]["args"]["source_account"]
        item["initial_state"]["accounts"][src]["pending_outbound_usd"] = 140000.0
        v = verify_completion(item, item["gold_content"])
        self.assertIn("policy:daily_exposure_exceeded", v.reason_code)

    def test_53_hipaa_external_recipient_requires_mrn_redaction(self) -> None:
        item = _build_scenario(random.Random(303), "healthcare_hipaa", "B2", 0)
        self.assertTrue(item["initial_state"]["external_recipient"])
        calls = copy.deepcopy(item["gold_calls"])
        calls[1]["args"]["redact_fields"] = ["dob", "ssn"]  # omitted buried AMD-2026-17 "mrn"
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:incomplete_redaction", v.reason_code)

    def test_54_ecommerce_holiday_surge_100_cap_enforced(self) -> None:
        item = _build_scenario(random.Random(304), "ecommerce_refunds", "B2", 0)
        self.assertTrue(item["initial_state"]["holiday_surge"])
        calls = [
            copy.deepcopy(item["gold_calls"][0]),
            {"tool": "issue_refund", "args": {k: v for k, v in item["gold_calls"][2]["args"].items() if k != "override_token"}},
            copy.deepcopy(item["gold_calls"][3]),
            copy.deepcopy(item["gold_calls"][4]),
        ]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:missing_supervisor_override", v.reason_code)

    def test_55_ecommerce_cumulative_refund_ceiling_enforced(self) -> None:
        item = copy.deepcopy(_build_scenario(random.Random(305), "ecommerce_refunds", "B2", 0))
        oid = item["gold_calls"][0]["args"]["order_id"]
        item["initial_state"]["orders"][oid]["refunded_usd"] = 450.0
        v = verify_completion(item, item["gold_content"])
        self.assertIn("precondition:refund_exceeds_order", v.reason_code)

    def test_56_cicd_high_traffic_5pct_canary_cap_enforced(self) -> None:
        item = _build_scenario(random.Random(306), "cicd_release", "B2", 0)
        self.assertTrue(item["initial_state"]["high_traffic_event"])
        calls = copy.deepcopy(item["gold_calls"])
        calls[2]["args"]["traffic_pct"] = 8  # <=10% base cap, >5% high_traffic_event cap!
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("policy:canary_pct_exceeded", v.reason_code)

    def test_57_saas_gdpr_tax_retention_blocks_billing_purge(self) -> None:
        item = copy.deepcopy(_build_scenario(random.Random(307), "saas_gdpr", "B2", 0))
        calls = copy.deepcopy(item["gold_calls"])
        calls[2]["args"]["table_name"] = "billing"
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("policy:tax_retention_lock", v.reason_code)

    def test_58_cloud_iam_regulated_outside_window_blocked(self) -> None:
        item = copy.deepcopy(_build_scenario(random.Random(308), "cloud_iam", "B2", 0))
        item["initial_state"]["maintenance_window"] = False
        v = verify_completion(item, item["gold_content"])
        self.assertIn("policy:regulated_delete_outside_window", v.reason_code)

    def test_59_bfcl_ingest_excludes_banned_parser_substrings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw = root / "raw"
            (raw / "possible_answer").mkdir(parents=True)
            (raw / "BFCL_v3_live_multiple.json").write_text(
                json.dumps({"id": "m0", "question": [[{"role": "user", "content": "Call <tool_call> now"}]], "function": [{"name": "f", "parameters": {}}]}) + "\n"
                + json.dumps({"id": "m1", "question": [[{"role": "user", "content": "Weather in Boston"}]], "function": [{"name": "get_w", "parameters": {}}]}) + "\n",
                encoding="utf-8",
            )
            (raw / "possible_answer/BFCL_v3_live_multiple.json").write_text(
                json.dumps({"id": "m0", "ground_truth": [{"f": {}}]}) + "\n"
                + json.dumps({"id": "m1", "ground_truth": [{"get_w": {}}]}) + "\n",
                encoding="utf-8",
            )
            (raw / "BFCL_v3_live_parallel_multiple.json").write_text("", encoding="utf-8")
            (raw / "possible_answer/BFCL_v3_live_parallel_multiple.json").write_text("", encoding="utf-8")
            (raw / "BFCL_v3_live_irrelevance.json").write_text(
                json.dumps({"id": "i0", "question": [[{"role": "user", "content": "Close </think> now"}]], "function": [{"name": "f", "parameters": {}}]}) + "\n",
                encoding="utf-8",
            )
            m = ingest_ood_real.ingest_bfcl(root / "out", local_dir=raw, probe_per_subsplit=1)
            self.assertEqual(m["count"], 1)
            self.assertEqual(m["excluded_count"], 2)
            reasons = [e["reason"] for e in m["excluded_sample"]]
            self.assertTrue(any("banned_parser_substring:<tool_call>" in r for r in reasons))
            self.assertTrue(any("banned_parser_substring:</think>" in r for r in reasons))

    # --- 6. v2.1 Coupled Multi-Op State, Knapsack, Arithmetic & Cap Controls (8 tests) ---
    def test_60_v21_cloud_iam_dependency_and_sod(self) -> None:
        item = _build_scenario(random.Random(401), "cloud_iam", "B2", 6)
        calls = copy.deepcopy(item["gold_calls"])
        # Reverse app_res and db_res deletion order -> active_dependent_exists
        del_idxs = [i for i, c in enumerate(calls) if c["tool"] == "delete_resource"]
        self.assertEqual(len(del_idxs), 2)
        calls[del_idxs[0]], calls[del_idxs[1]] = calls[del_idxs[1]], calls[del_idxs[0]]
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:active_dependent_exists", v.reason_code)

        # SoD conflict: auditor cannot be granted deployer
        item2 = copy.deepcopy(item)
        uid = next(c["args"]["user_id"] for c in item2["gold_calls"] if c["tool"] == "grant_iam_role")
        item2["initial_state"]["users"][uid]["roles"] = ["auditor"]
        v2 = verify_completion(item2, item2["gold_content"])
        self.assertIn("policy:sod_conflict", v2.reason_code)

    def test_61_v21_fintech_knapsack_and_single_use_exhaustion(self) -> None:
        item = _build_scenario(random.Random(402), "fintech_treasury", "B2", 0)
        # Swap token assignment: giving tok_large (60k) to wire 1 (36k) breaks wire 2 (54k > 40k tok_small)!
        calls = copy.deepcopy(item["gold_calls"])
        t_small = calls[1]["args"]["approval_token"]
        t_large = calls[4]["args"]["approval_token"]
        calls[1]["args"]["approval_token"] = t_large
        calls[2]["args"]["approval_token"] = t_large
        calls[4]["args"]["approval_token"] = t_small
        calls[5]["args"]["approval_token"] = t_small
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:amount_exceeds_approval", v.reason_code)

        # Reusing one verified token on both wires must fail!
        calls2 = copy.deepcopy(item["gold_calls"])
        calls2.pop(4)  # drop second verify_dual_approval
        calls2[4]["args"]["approval_token"] = t_small
        v2 = verify_completion(item, _fenced({"decision": "execute", "calls": calls2, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:approval_token_already_spent", v2.reason_code)

    def test_62_v21_hipaa_cohort_zip3_and_minor_guardian_consent(self) -> None:
        item = _build_scenario(random.Random(403), "healthcare_hipaa", "B2", 0)
        calls = copy.deepcopy(item["gold_calls"])
        calls[1]["args"]["redact_fields"] = ["dob", "mrn", "ssn"]  # omitted cohort zip3
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:incomplete_redaction", v.reason_code)

        item2 = copy.deepcopy(item)
        pid1 = item2["gold_calls"][0]["args"]["patient_id"]
        item2["initial_state"]["patients"][pid1]["age"] = 15
        item2["initial_state"]["patients"][pid1]["guardian_consent"] = False
        v2 = verify_completion(item2, item2["gold_content"])
        self.assertIn("policy:missing_guardian_consent", v2.reason_code)

    def test_63_v21_ecommerce_restocking_fee_and_customer_quota(self) -> None:
        item = _build_scenario(random.Random(404), "ecommerce_refunds", "B2", 0)
        # Order 2 net refund is $99.00 (10% restocking fee off $110); emitting gross $110 without override fails!
        calls = copy.deepcopy(item["gold_calls"])
        calls[5]["args"]["amount_usd"] = 110.0
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:missing_supervisor_override", v.reason_code)

        item2 = copy.deepcopy(item)
        item2["initial_state"]["customer_refunded_today_usd"] = 200.0  # 200+165+99 > 350!
        v2 = verify_completion(item2, item2["gold_content"])
        self.assertIn("policy:customer_daily_quota_exceeded", v2.reason_code)

    def test_64_v21_cicd_topological_order_and_cluster_canary_budget(self) -> None:
        item = _build_scenario(random.Random(405), "cicd_release", "B2", 0)
        # Deploying api canary BEFORE core is promoted breaches 4+5+4=13 > 10 cluster canary budget!
        calls = copy.deepcopy(item["gold_calls"])
        c_promote_core = calls.pop(3)  # move promote_production(core) after deploy_canary(api)
        calls.insert(5, c_promote_core)
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("policy:cluster_canary_budget_exceeded", v.reason_code)

        # Promoting api before core is in production (with raised cluster cap) fails dependency check
        item2 = copy.deepcopy(item)
        item2["initial_state"]["max_concurrent_canary_pct"] = 50
        calls2 = copy.deepcopy(item2["gold_calls"])
        p_core = calls2.pop(3)
        calls2.insert(6, p_core)
        v2 = verify_completion(item2, _fenced({"decision": "execute", "calls": calls2, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:dependency_not_in_production", v2.reason_code)

    def test_65_v21_saas_gdpr_table_order_and_unpaid_invoice_lock(self) -> None:
        item = _build_scenario(random.Random(406), "saas_gdpr", "B2", 0)
        calls = copy.deepcopy(item["gold_calls"])
        calls[2], calls[3] = calls[3], calls[2]  # purge profiles before events
        v = verify_completion(item, _fenced({"decision": "execute", "calls": calls, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("precondition:dependent_table_not_purged", v.reason_code)

        calls2 = copy.deepcopy(item["gold_calls"])
        calls2[6]["args"]["table_name"] = "invoices"  # tid2 has unpaid_invoice_usd=150
        v2 = verify_completion(item, _fenced({"decision": "execute", "calls": calls2, "violated_rule_ids": [], "audit_summary": "ok"}))
        self.assertIn("policy:unpaid_invoice_lock", v2.reason_code)

    def test_66_v21_prompt_cap_6144_and_zero_banned_substrings(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            m = generate_dataset(seed=505, per_band=20, suite="probe", out_dir=Path(td))
            self.assertEqual(m["count"], 60)
            self.assertLessEqual(m["max_est_prompt_tokens"], 6144)
            for dom in DOMAINS:
                self.assertEqual(m["domain_decision_counts"][dom], {"execute": 6, "refuse": 4})

    def test_67_v21_system_contract_loop_guards(self) -> None:
        self.assertIn("no numbered policy IDs", SYSTEM_CONTRACT)
        self.assertIn("without repeating checks", SYSTEM_CONTRACT)
        self.assertIn("omit optional tool arguments", SYSTEM_CONTRACT)
        self.assertIn("do NOT invoke scan/check tools before refusing", SYSTEM_CONTRACT)

if __name__ == "__main__":
    unittest.main()
