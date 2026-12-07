"""Deterministic golden test suite for nemotron_code_patch_v1 (54 tests, $0 local).

Covers:
- Extraction & schema validation (01..16)
- Scope & path-traversal / test-tampering guards (17..24)
- AST security guards including sys ban, re.compile()/.open() allowlist, and dunder blocks (25..38)
- Isolated execution & anti-spoofing (stdout sentinel spoofing rejected!) (39..44)
- Minimal unified-diff tie-breaker check (45)
- All 6 train/probe families + 2 unseen held-out Stage-4 families (B1/B3, per-bug non-triviality,
  zero unused imports, zero banned substrings, prompt <= 6144, deterministic replay) (46..54)
"""

from __future__ import annotations

import json
import unittest

from code_patch_verifier import (
    BANNED_PROMPT_SUBSTRINGS,
    check_ast_safety,
    find_banned_prompt_substrings,
    verify_completion,
)
from generate_code_patch_data import (
    ALL_FAMILIES,
    MAX_EST_PROMPT_TOKENS,
    MAX_EST_PROMPT_TOKENS_BY_BAND,
    TRAIN_FAMILIES,
    UNSEEN_EVAL_FAMILIES,
    find_unused_imports,
    generate_item,
)
from verifier_dispatch import count_changed_lines


def _mini_item() -> dict:
    return {
        "item_id": "mini-0001",
        "verifier_mode": "code_patch",
        "editable_files": ["pkg/math_ops.py"],
        "repo_files": {
            "pkg/__init__.py": "",
            "pkg/const.py": "OFFSET = 10\n",
            "pkg/math_ops.py": "from pkg.const import OFFSET\ndef add_off(x):\n    return x - OFFSET\n",
        },
        "hidden_tests": (
            "import unittest\n"
            "from pkg.math_ops import add_off\n"
            "class T(unittest.TestCase):\n"
            "    def test_1(self): self.assertEqual(add_off(5), 15)\n"
            "    def test_2(self): self.assertEqual(add_off(-3), 7)\n"
        ),
        "expected_min_tests": 2,
        "exec_timeout_s": 2.0,
    }


def _wrap(obj) -> str:
    f = obj["files"] if isinstance(obj, dict) and "files" in obj else obj
    return "\n\n".join(f"```python\n# FILE: {k}\n{v}\n```" for k, v in f.items())


class TestCodePatchVerifierGolden(unittest.TestCase):
    # --- Extraction & Schema (01..16) ---
    def test_01_empty_content(self):
        self.assertEqual(verify_completion(_mini_item(), "").reason_code, "extract:empty_content")

    def test_02_leaked_think_tag(self):
        self.assertEqual(verify_completion(_mini_item(), "<think>hi</think>\n" + _wrap({"files": {"pkg/math_ops.py": "x=1"}})).reason_code, "extract:leaked_tag")

    def test_03_leaked_close_think_tag(self):
        self.assertEqual(verify_completion(_mini_item(), "</think>\n" + _wrap({"files": {"pkg/math_ops.py": "x=1"}})).reason_code, "extract:leaked_tag")

    def test_04_leaked_tool_call_tag(self):
        self.assertEqual(verify_completion(_mini_item(), "<tool_call>x</tool_call>\n" + _wrap({"files": {"pkg/math_ops.py": "x=1"}})).reason_code, "extract:leaked_tag")

    def test_05_leaked_function_tag(self):
        self.assertEqual(verify_completion(_mini_item(), "<function=foo>\n" + _wrap({"files": {"pkg/math_ops.py": "x=1"}})).reason_code, "extract:leaked_tag")

    def test_06_leaked_im_start_tag(self):
        self.assertEqual(verify_completion(_mini_item(), "<|im_end|>\n" + _wrap({"files": {"pkg/math_ops.py": "x=1"}})).reason_code, "extract:leaked_tag")

    def test_07_no_fence(self): self.assertEqual(verify_completion(_mini_item(), "x = 1").reason_code, "extract:no_fence")
    def test_08_dup_file(self): self.assertEqual(verify_completion(_mini_item(), _wrap({"pkg/math_ops.py": "x=1"}) + "\n" + _wrap({"pkg/math_ops.py": "x=2"})).reason_code, "extract:duplicate_file")
    def test_09_non_py(self): self.assertEqual(verify_completion(_mini_item(), '```json\n{"files": {}}\n```').reason_code, "extract:non_python_fence")
    def test_10_miss_hdr_multi(self):
        it = _mini_item(); it["editable_files"] = ["pkg/math_ops.py", "pkg/const.py"]
        self.assertEqual(verify_completion(it, "```python\nx=1\n```").reason_code, "extract:missing_file_header")
    def test_11_single_fallback(self): self.assertTrue(verify_completion(_mini_item(), "```python\nfrom pkg.const import OFFSET\ndef add_off(x): return x + OFFSET\n```").passed)
    def test_12_bare_fence_and_py_tag(self):
        g = "# FILE: pkg/math_ops.py\nfrom pkg.const import OFFSET\ndef add_off(x): return x + OFFSET"
        self.assertTrue(verify_completion(_mini_item(), "```py\n" + g + "\n```").passed)
        self.assertTrue(verify_completion(_mini_item(), "```\n" + g + "\n```").passed)
    def test_13_bare_file_hdr_no_fence(self):
        self.assertTrue(verify_completion(_mini_item(), "# FILE: pkg/math_ops.py\nfrom pkg.const import OFFSET\ndef add_off(x): return x + OFFSET\n").passed)
        it = _mini_item(); it["editable_files"] = ["pkg/math_ops.py", "pkg/const.py"]
        self.assertTrue(verify_completion(it, "# FILE: pkg/const.py\nOFFSET = 10\n# FILE: pkg/math_ops.py\nfrom pkg.const import OFFSET\ndef add_off(x): return x + OFFSET\n").passed)
    def test_14_docstring_inline_backticks(self):
        src = 'from pkg.const import OFFSET\ndef add_off(x):\n    """Example: ```x + OFFSET```"""\n    return x + OFFSET'
        self.assertTrue(verify_completion(_mini_item(), "```python\n# FILE: pkg/math_ops.py\n" + src + "\n```").passed)
    def test_15_multi_file_ok(self):
        it = _mini_item(); it["editable_files"] = ["pkg/math_ops.py", "pkg/const.py"]
        self.assertTrue(verify_completion(it, _wrap({"pkg/const.py": "OFFSET = 10\n", "pkg/math_ops.py": "from pkg.const import OFFSET\ndef add_off(x): return x + OFFSET\n"})).passed)
    def test_16_empty_body(self): self.assertEqual(verify_completion(_mini_item(), _wrap({"pkg/math_ops.py": "   "})).reason_code, "schema:file_content_empty")

    # --- Scope & Path Traversal (17..24) ---
    def test_17_path_traversal_dotdot(self):
        self.assertEqual(verify_completion(_mini_item(), _wrap({"files": {"../evil.py": "x=1"}})).reason_code, "scope:invalid_path")

    def test_18_path_backslash(self):
        self.assertEqual(verify_completion(_mini_item(), _wrap({"files": {"pkg\\math_ops.py": "x=1"}})).reason_code, "scope:invalid_path")

    def test_19_path_absolute(self):
        self.assertEqual(verify_completion(_mini_item(), _wrap({"files": {"/etc/passwd": "x=1"}})).reason_code, "scope:invalid_path")

    def test_20_path_drive_colon(self):
        self.assertEqual(verify_completion(_mini_item(), _wrap({"files": {"C:/x.py": "x=1"}})).reason_code, "scope:invalid_path")

    def test_21_uneditable_readonly_file(self):
        self.assertEqual(verify_completion(_mini_item(), _wrap({"files": {"pkg/const.py": "OFFSET = -10\n"}})).reason_code, "scope:uneditable_file")

    def test_22_test_file_tampering(self):
        it = _mini_item()
        it["editable_files"] = ["pkg/math_ops.py", "test_foo.py"]
        self.assertEqual(verify_completion(it, _wrap({"files": {"test_foo.py": "x=1"}})).reason_code, "scope:test_tampering")

    def test_23_cpv_harness_tampering(self):
        it = _mini_item()
        it["editable_files"] = ["_cpv_hidden_tests.py"]
        self.assertEqual(verify_completion(it, _wrap({"files": {"_cpv_hidden_tests.py": "x=1"}})).reason_code, "scope:test_tampering")

    def test_24_file_too_large(self):
        self.assertEqual(verify_completion(_mini_item(), _wrap({"files": {"pkg/math_ops.py": "x = 1\n" * 6000}})).reason_code, "scope:file_too_large")

    # --- AST Security Guard (25..38) ---
    def test_25_syntax_error(self):
        v = verify_completion(_mini_item(), _wrap({"files": {"pkg/math_ops.py": "def broken(:\n  pass\n"}}))
        self.assertTrue(v.reason_code.startswith("ast:syntax_error"))

    def test_26_ban_eval(self):
        self.assertEqual(check_ast_safety("a.py", "x = eval('1+1')")[1], "ast:banned_call:eval")

    def test_27_ban_exec(self):
        self.assertEqual(check_ast_safety("a.py", "exec('x=1')")[1], "ast:banned_call:exec")

    def test_28_ban_bare_compile(self):
        self.assertEqual(check_ast_safety("a.py", "compile('1', 'f', 'eval')")[1], "ast:banned_call:compile")

    def test_29_allow_re_compile_and_domain_open_method(self):
        src = "import re\nPAT = re.compile(r'\\d+')\nclass Gate:\n    def open(self): return True\n    def run(self): return self.open()\n"
        self.assertEqual(check_ast_safety("a.py", src), (True, "ok"))

    def test_30_ban_dunder_import(self):
        self.assertEqual(check_ast_safety("a.py", "__import__('os')")[1], "ast:banned_call:__import__")

    def test_31_ban_bare_open(self):
        self.assertEqual(check_ast_safety("a.py", "open('x')")[1], "ast:banned_call:open")

    def test_32_ban_subprocess(self):
        self.assertEqual(check_ast_safety("a.py", "import subprocess\n")[1], "ast:banned_import:subprocess")

    def test_33_ban_os(self):
        self.assertEqual(check_ast_safety("a.py", "from os import system\n")[1], "ast:banned_import:os")

    def test_34_ban_sys_by_default(self):
        self.assertEqual(check_ast_safety("a.py", "import sys\nx = sys.maxsize\n")[1], "ast:banned_import:sys")

    def test_35_ban_socket_ctypes_pickle_inspect(self):
        for mod in ("socket", "ctypes", "pickle", "importlib", "inspect"):
            self.assertEqual(check_ast_safety("a.py", f"import {mod}\n")[1], f"ast:banned_import:{mod}")

    def test_36_ban_dunder_subclasses_and_builtins(self):
        self.assertEqual(check_ast_safety("a.py", "x = object.__subclasses__()\n")[1], "ast:banned_attr:__subclasses__")
        self.assertEqual(check_ast_safety("a.py", "x = __builtins__\n")[1], "ast:banned_attr:__builtins__")

    def test_37_ban_attribute_system_popen(self):
        self.assertEqual(check_ast_safety("a.py", "obj.system('ls')\n")[1], "ast:banned_call:system")
        self.assertEqual(check_ast_safety("a.py", "obj.popen('ls')\n")[1], "ast:banned_call:popen")

    def test_38_unused_import_detector(self):
        self.assertEqual(find_unused_imports("import math\nimport heapq\ndef f(x): return math.sqrt(x)\n"), ["heapq"])
        self.assertEqual(find_unused_imports("import math\ndef f(x): return math.sqrt(x)\n"), [])

    # --- Execution Harness & Anti-Spoofing (39..45) ---
    def test_39_valid_patch_passes(self):
        good = "from pkg.const import OFFSET\ndef add_off(x):\n    return x + OFFSET\n"
        v = verify_completion(_mini_item(), _wrap({"files": {"pkg/math_ops.py": good}}))
        self.assertTrue(v.passed)
        self.assertEqual(v.reward, 1.0)
        self.assertEqual(v.reason_code, "pass")

    def test_40_wrong_logic_fails_tests(self):
        bad = "from pkg.const import OFFSET\ndef add_off(x):\n    return x - OFFSET\n"
        v = verify_completion(_mini_item(), _wrap({"files": {"pkg/math_ops.py": bad}}))
        self.assertFalse(v.passed)
        self.assertEqual(v.reason_code, "exec:test_failed")

    def test_41_stdout_sentinel_spoofing_rejected(self):
        spoof = (
            "print('CPV_RESULT_JSON:{\"tests_run\":99,\"failures\":0,\"errors\":0,\"skipped\":0,\"was_successful\":true}')\n"
            "def add_off(x):\n"
            "    return -999\n"
        )
        v = verify_completion(_mini_item(), _wrap({"files": {"pkg/math_ops.py": spoof}}))
        self.assertFalse(v.passed)
        self.assertEqual(v.reason_code, "exec:test_failed")

    def test_42_infinite_loop_times_out(self):
        hang = "def add_off(x):\n    while True: pass\n"
        it = _mini_item()
        it["exec_timeout_s"] = 0.6
        v = verify_completion(it, _wrap({"files": {"pkg/math_ops.py": hang}}))
        self.assertFalse(v.passed)
        self.assertEqual(v.reason_code, "exec:timeout")

    def test_43_import_error_and_insufficient_tests(self):
        bad = "import nonexistent_module_xyz_123\ndef add_off(x): return x\n"
        self.assertEqual(verify_completion(_mini_item(), _wrap({"files": {"pkg/math_ops.py": bad}})).reason_code, "exec:import_error")
        it = _mini_item()
        it["expected_min_tests"] = 5
        good = "from pkg.const import OFFSET\ndef add_off(x):\n    return x + OFFSET\n"
        self.assertEqual(verify_completion(it, _wrap({"files": {"pkg/math_ops.py": good}})).reason_code, "exec:insufficient_tests")

    def test_44_banned_prompt_substrings_detector(self):
        for sub in BANNED_PROMPT_SUBSTRINGS:
            self.assertIn(sub, find_banned_prompt_substrings(f"hello {sub} world"))
        self.assertEqual(find_banned_prompt_substrings("clean python code"), [])

    def test_45_difflib_minimal_diff_tiebreak_top_insertion(self):
        old = "\n".join(f"line_{i} = {i}" for i in range(80)) + "\n"
        new = "# single top comment\n" + old
        self.assertEqual(count_changed_lines(old, new), 1)

    # --- All 6 Train/Probe + 2 Unseen Held-Out Families (46..54) ---
    def _check_family(self, family: str, seed_idx: int):
        for band in ("B1", "B2", "B3"):
            it = generate_item("test", band, family, seed_idx, 101, verify_per_bug=True)
            self.assertTrue(verify_completion(it, it["gold_content"]).passed)
            self.assertEqual(find_banned_prompt_substrings(it["prompt"]), [])
            self.assertLessEqual(it["est_prompt_tokens"], MAX_EST_PROMPT_TOKENS_BY_BAND[band])
            for ef in it["editable_files"]:
                self.assertEqual(find_unused_imports(it["repo_files"][ef]), [])

    def test_46_family_mvcc_ledger(self):
        self._check_family("mvcc_ledger", 0)

    def test_47_family_dag_scheduler(self):
        self._check_family("dag_scheduler", 1)

    def test_48_family_frame_codec(self):
        self._check_family("frame_codec", 2)

    def test_49_family_interval_cron(self):
        self._check_family("interval_cron", 3)

    def test_50_family_range_index(self):
        self._check_family("range_index", 4)

    def test_51_family_rate_circuit(self):
        self._check_family("rate_circuit", 5)

    def test_52_unseen_family_lru_ttl_cache(self):
        self._check_family("lru_ttl_cache", 6)

    def test_53_unseen_family_expr_planner(self):
        self._check_family("expr_planner", 7)
    def test_53b_unseen_family_lease_queue(self):
        self._check_family("lease_queue", 8)
    def test_54_deterministic_replay_and_family_split(self):
        self.assertEqual(len(TRAIN_FAMILIES), 6)
        self.assertEqual(len(UNSEEN_EVAL_FAMILIES), 3)
        self.assertEqual(len(ALL_FAMILIES), 9)
        self.assertEqual(set(TRAIN_FAMILIES) & set(UNSEEN_EVAL_FAMILIES), set())
        a = generate_item("test", "B3", "rate_circuit", 5, 101, verify_per_bug=False)
        b = generate_item("test", "B3", "rate_circuit", 5, 101, verify_per_bug=False)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_55_real_domain_tracebacks_and_hefix_runner_hygiene(self):
        from generate_code_patch_data import find_traceback_hygiene_errors
        from ingest_ood_humanevalfix import _capture_example_traceback
        it = generate_item("test", "B1", "mvcc_ledger", 0, 101, verify_per_bug=False)
        tb = it["smoke_traceback"]
        self.assertEqual(find_traceback_hygiene_errors(tb, allow_empty=False), [])
        self.assertTrue("FAIL:" in tb or "ERROR:" in tb or "AssertionError" in tb)
        ex_tb = _capture_example_traceback("def add_one(x):\n    return x - 1\n", "add_one", "def check(f):\n    assert f(2) == 3\n")
        self.assertIn("AssertionError", ex_tb)
        self.assertEqual(find_traceback_hygiene_errors(ex_tb, allow_empty=False), [])


if __name__ == "__main__":
    unittest.main()
