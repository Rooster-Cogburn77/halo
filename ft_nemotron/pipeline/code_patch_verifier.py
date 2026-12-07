"""Deterministic local execution verifier for nemotron_code_patch_v1 ($0, stdlib-only).

Hardened security & contract enforcement:
- Fenced ```python (or ```py / bare ```) block(s) with `# FILE: <path>` on line 1 (plus bare `# FILE: <path>` fallback with zero security weakening).
- Zero leaked parser-trigger tags (<think>, </think>, <tool_call>, </tool_call>, <function=, <|im_).
- Strict scope guard: only declared editable_files may be patched; test files and path traversal rejected.
- AST static guard:
    * Bans dangerous imports (`sys`, `os`, `subprocess`, `socket`, `ctypes`, `importlib`, `pickle`, `inspect`, etc.).
    * Matches `BANNED_CALL_NAMES` strictly on bare `ast.Name` calls (`eval`, `exec`, `compile`, `open`, etc.)
      and narrow `BANNED_METHOD_CALLS` on `ast.Attribute` calls so legitimate `re.compile(...)` and `.open()` pass.
- Anti-spoofing isolated subprocess `unittest` execution (`python -I -B`, timeout=5s):
    * Repo files live in `<tmp>/repo`, while the runner writes the result JSON to an external private
      `<tmp>/.cpv_res_<nonce>.json` path carrying a per-run cryptographic nonce.
    * `sys.stdout` and `sys.stderr` are redirected to an in-memory buffer BEFORE importing tests/user code
      and throughout test execution, closing stdout sentinel spoofing completely.
"""

from __future__ import annotations

import ast
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_FILE_HDR_RE = re.compile(r"^\s*#\s*FILE:\s*(\S.*?)\s*$")
_FENCE_RE = re.compile(r"^[ \t]*```([^\n`]*)\n(.*?)^[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE)
_LEAKED_TAG_RE = re.compile(r"</?(?:think|tool_call)\b|<function=|<\|im_", re.IGNORECASE)
BANNED_PROMPT_SUBSTRINGS = (
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "<|im_",
)

MAX_PATCH_FILE_CHARS = 32_000
DEFAULT_EXEC_TIMEOUT_S = 5.0

BANNED_IMPORT_ROOTS = frozenset(
    {
        "builtins",
        "ctypes",
        "fcntl",
        "ftplib",
        "gc",
        "glob",
        "http",
        "importlib",
        "inspect",
        "marshal",
        "multiprocessing",
        "os",
        "pathlib",
        "pickle",
        "pty",
        "pytest",
        "resource",
        "shelve",
        "shutil",
        "signal",
        "smtplib",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "unittest",
        "urllib",
        "xmlrpc",
    }
)

# Bare function calls (ast.Name) banned
BANNED_CALL_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "globals",
        "input",
        "locals",
        "open",
        "vars",
    }
)

# Narrow dangerous attribute calls (ast.Attribute) banned — allows re.compile(), obj.open(), etc.
BANNED_METHOD_CALLS = frozenset(
    {
        "__import__",
        "eval",
        "exec",
        "popen",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "system",
    }
)

BANNED_ATTR_NAMES = frozenset(
    {
        "__builtins__",
        "__class__",
        "__globals__",
        "__import__",
        "__subclasses__",
        "_getframe",
        "environ",
        "modules",
        "popen",
        "setprofile",
        "settrace",
        "system",
    }
)

_ISOLATED_RUNNER_SRC = r"""import io
import json
import sys
import traceback
import unittest
from pathlib import Path


def main() -> int:
    repo_dir = sys.argv[1]
    result_path = Path(sys.argv[2])
    nonce = sys.argv[3]
    sys.path.insert(0, repo_dir)

    sink_out = io.StringIO()
    sink_err = io.StringIO()
    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = sink_out
    sys.stderr = sink_err
    try:
        try:
            import _cpv_hidden_tests as mod
        except Exception as exc:
            kind = "import_error" if isinstance(exc, ImportError) else ("syntax_error" if isinstance(exc, SyntaxError) else "runtime_error")
            payload = {
                "nonce": nonce,
                "load_error": kind,
                "error_tail": traceback.format_exc()[-400:],
            }
            result_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
            return 2

        loader = unittest.TestLoader()
        suite = loader.loadTestsFromModule(mod)
        runner = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0)
        res = runner.run(suite)
        first_err = ""
        if res.failures:
            first_err = str(res.failures[0][0])
        elif res.errors:
            first_err = str(res.errors[0][0])
        payload = {
            "nonce": nonce,
            "load_error": "",
            "tests_run": res.testsRun,
            "failures": len(res.failures),
            "errors": len(res.errors),
            "skipped": len(res.skipped),
            "was_successful": bool(res.wasSuccessful()),
            "first_failure": first_err,
        }
        result_path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        return 0 if res.wasSuccessful() else 1
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err


if __name__ == "__main__":
    raise SystemExit(main())
"""


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reward: float
    reason_code: str
    details: dict[str, Any] = field(default_factory=dict)


def find_banned_prompt_substrings(text: str) -> list[str]:
    low = text.lower()
    return [sub for sub in BANNED_PROMPT_SUBSTRINGS if sub in low]


def _is_safe_rel_path(path_str: str) -> bool:
    if not isinstance(path_str, str) or not path_str.strip():
        return False
    if "\x00" in path_str or "\\" in path_str or path_str.startswith("/"):
        return False
    if ":" in path_str:
        return False
    parts = path_str.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    return True


def format_patch_blocks(files: dict[str, str]) -> str:
    return "\n\n".join(f"```python\n# FILE: {p}\n{files[p].replace(chr(13), '').rstrip(chr(10))}\n```" for p in sorted(files))


def extract_patch_envelope(content: str, editable_files: list[str] | tuple[str, ...] | None = None) -> tuple[dict[str, str] | None, str]:
    if not isinstance(content, str) or not content.strip():
        return None, "extract:empty_content"
    if _LEAKED_TAG_RE.search(content):
        return None, "extract:leaked_tag"
    norm = content.replace("\r\n", "\n").replace("\r", "\n")
    matches = list(_FENCE_RE.finditer(norm))
    entries: list[tuple[str, str]] = []
    if matches:
        for m in matches:
            if m.group(1).strip().lower() not in ("python", "py", ""):
                return None, "extract:non_python_fence"
            raw_body = m.group(2)
            lines = raw_body.splitlines()
            fi = next((i for i, ln in enumerate(lines) if ln.strip()), None)
            if fi is None:
                return None, "schema:file_content_empty"
            hdr = _FILE_HDR_RE.match(lines[fi])
            if hdr:
                path, src = hdr.group(1).strip(), "\n".join(lines[fi + 1 :]).strip("\n")
                src = (src + "\n") if src else ""
            elif len(matches) == 1 and editable_files is not None and len(editable_files) == 1:
                path, src = editable_files[0], raw_body
            else:
                return None, "extract:missing_file_header"
            entries.append((path, src))
    else:
        lines = norm.splitlines()
        hdr_idxs = [(i, _FILE_HDR_RE.match(ln)) for i, ln in enumerate(lines)]
        hdr_idxs = [(i, m) for i, m in hdr_idxs if m is not None]
        if not hdr_idxs:
            return None, "extract:no_fence"
        for k, (idx, m) in enumerate(hdr_idxs):
            end = hdr_idxs[k + 1][0] if k + 1 < len(hdr_idxs) else len(lines)
            src = "\n".join(lines[idx + 1 : end]).strip("\n")
            entries.append((m.group(1).strip(), (src + "\n") if src else ""))
    out: dict[str, str] = {}
    for path, src in entries:
        if not _is_safe_rel_path(path):
            return None, "scope:invalid_path"
        if path in out:
            return None, "extract:duplicate_file"
        if not src.strip():
            return None, "schema:file_content_empty"
        if len(src) > MAX_PATCH_FILE_CHARS:
            return None, "scope:file_too_large"
        out[path] = src
    return out, "ok"


def check_ast_safety(
    rel_path: str,
    src: str,
    *,
    allow_imports: frozenset[str] = frozenset(),
) -> tuple[bool, str]:
    """Parse Python AST and enforce deterministic security & anti-cheating rules."""
    try:
        tree = ast.parse(src, filename=rel_path)
    except SyntaxError as exc:
        return False, f"ast:syntax_error:L{exc.lineno or 0}"

    banned_roots = BANNED_IMPORT_ROOTS - allow_imports
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in banned_roots:
                    return False, f"ast:banned_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in banned_roots:
                return False, f"ast:banned_import:{mod}"
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in BANNED_CALL_NAMES:
                return False, f"ast:banned_call:{fn.id}"
            if isinstance(fn, ast.Attribute) and fn.attr in BANNED_METHOD_CALLS:
                return False, f"ast:banned_call:{fn.attr}"
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTR_NAMES:
                return False, f"ast:banned_attr:{node.attr}"
        elif isinstance(node, ast.Name):
            if node.id == "__builtins__":
                return False, "ast:banned_attr:__builtins__"
    return True, "ok"


def _minimal_subprocess_env() -> dict[str, str]:
    env: dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "TEMP", "TMP"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


def run_isolated_unittest(
    repo_files: dict[str, str],
    patched_files: dict[str, str],
    hidden_tests_src: str,
    *,
    expected_min_tests: int = 1,
    timeout_s: float = DEFAULT_EXEC_TIMEOUT_S,
) -> Verdict:
    """Materialize repo + patched files in isolated temp dir and verify via nonce-bound external result file."""
    with tempfile.TemporaryDirectory(prefix="nemotron_cpv_") as td:
        outer = Path(td)
        repo_dir = outer / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)

        merged = dict(repo_files)
        merged.update(patched_files)
        for rel, text in merged.items():
            if not _is_safe_rel_path(rel):
                return Verdict(False, 0.0, "scope:invalid_path", {"path": rel})
            fp = repo_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8"))

        (repo_dir / "_cpv_hidden_tests.py").write_bytes(
            hidden_tests_src.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
        )
        nonce = secrets.token_hex(16)
        runner_path = outer / f"_cpv_runner_{nonce[:8]}.py"
        result_path = outer / f".cpv_res_{nonce}.json"
        runner_path.write_bytes(_ISOLATED_RUNNER_SRC.encode("utf-8"))

        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", str(runner_path), str(repo_dir), str(result_path), nonce],
                cwd=str(repo_dir),
                env=_minimal_subprocess_env(),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return Verdict(False, 0.0, "exec:timeout", {"timeout_s": timeout_s})

        if not result_path.is_file():
            err_tail = (proc.stderr or proc.stdout or "")[-300:]
            return Verdict(False, 0.0, "exec:runtime_error", {"rc": proc.returncode, "stderr_tail": err_tail})

        try:
            payload = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return Verdict(False, 0.0, "exec:runtime_error", {"rc": proc.returncode})

        if payload.get("nonce") != nonce:
            return Verdict(False, 0.0, "exec:nonce_mismatch")

        load_err = payload.get("load_error") or ""
        if load_err:
            return Verdict(False, 0.0, f"exec:{load_err}", {"stderr_tail": payload.get("error_tail", "")})

        tests_run = int(payload.get("tests_run", 0))
        skipped = int(payload.get("skipped", 0))
        failures = int(payload.get("failures", 0))
        errors = int(payload.get("errors", 0))
        was_ok = bool(payload.get("was_successful", False))

        if skipped > 0 or tests_run < expected_min_tests:
            return Verdict(
                False,
                0.0,
                "exec:insufficient_tests",
                {"tests_run": tests_run, "expected_min_tests": expected_min_tests, "skipped": skipped},
            )
        if not was_ok or failures > 0 or errors > 0 or proc.returncode != 0:
            return Verdict(
                False,
                0.0,
                "exec:test_failed",
                {
                    "tests_run": tests_run,
                    "failures": failures,
                    "errors": errors,
                    "first_failure": payload.get("first_failure", ""),
                },
            )
        return Verdict(True, 1.0, "pass", {"tests_run": tests_run})


def verify_completion(item: dict[str, Any], completion_text: str) -> Verdict:
    """Full end-to-end deterministic verification of a nemotron_code_patch_v1 completion."""
    files, reason = extract_patch_envelope(completion_text, editable_files=item.get("editable_files"))
    if files is None:
        return Verdict(False, 0.0, reason)

    editable = set(item.get("editable_files") or [])
    for path in files:
        low = path.lower()
        base = low.rsplit("/", 1)[-1]
        if base.startswith("test_") or "/tests/" in f"/{low}" or base.startswith("_cpv_"):
            return Verdict(False, 0.0, "scope:test_tampering", {"path": path})
        if path not in editable:
            return Verdict(False, 0.0, "scope:uneditable_file", {"path": path, "editable": sorted(editable)})

    allow_imports = frozenset(item.get("allow_imports") or [])
    for path, src in files.items():
        ok_ast, ast_reason = check_ast_safety(path, src, allow_imports=allow_imports)
        if not ok_ast:
            return Verdict(False, 0.0, ast_reason, {"path": path})

    timeout_s = float(item.get("exec_timeout_s") or DEFAULT_EXEC_TIMEOUT_S)
    min_tests = int(item.get("expected_min_tests") or 1)
    return run_isolated_unittest(
        repo_files=item["repo_files"],
        patched_files=files,
        hidden_tests_src=item["hidden_tests"],
        expected_min_tests=min_tests,
        timeout_s=timeout_s,
    )
