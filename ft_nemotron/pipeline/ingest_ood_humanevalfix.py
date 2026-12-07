"""Eval-only public MIT ood_real ingestion for bigcode/humanevalpack (Python humanevalfix, $0).

Hardened per Catch B & Polish #3:
- Preserves full function docstrings (HumanEvalFixDocs parity via row["prompt"] / docstring insertion).
- Captures authentic failing example_test tracebacks against buggy_src when example_test fails.
- Dynamically inspects check() arity via inspect.signature(check) and strips trailing check(...) via regex.
- Uses resilient huggingface_hub.hf_hub_download() with pinned repo revision and local cache.
- Renders into identical {"files": {"solution.py": "<complete updated file>"}} JSON contract,
  enforces zero banned parser-trigger substrings, and verifies 100% gold pass + 0% unpatched pass.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from code_patch_verifier import (
    find_banned_prompt_substrings,
    format_patch_blocks,
    run_isolated_unittest,
    verify_completion,
)
from generate_code_patch_data import MAX_EST_PROMPT_TOKENS, SYSTEM_CONTRACT_CODE_PATCH, _est_tokens, find_traceback_hygiene_errors, sanitize_traceback_paths

HEPACK_REPO = "bigcode/humanevalpack"
_TRAILING_CHECK_RE = re.compile(r"^\s*check\s*\([^)]*\)\s*$")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _assemble_solution_pair(row: dict[str, Any]) -> tuple[str, str]:
    """Assemble (buggy_src, gold_src) preserving the complete function docstring (HumanEvalFixDocs)."""
    imp = str(row.get("import") or "")
    decl = str(row.get("declaration") or "")
    prompt_hdr = str(row.get("prompt") or "")
    docstring = str(row.get("docstring") or "").strip()
    buggy_body = str(row.get("buggy_solution") or "")
    gold_body = str(row.get("canonical_solution") or "")

    # Preferred: bigcode/humanevalpack `prompt` contains imports + def signature + full docstring
    if prompt_hdr.strip():
        p_norm = prompt_hdr if prompt_hdr.endswith("\n") else (prompt_hdr + "\n")
        cand_buggy = p_norm + buggy_body
        cand_gold = p_norm + gold_body
        try:
            ast.parse(cand_buggy)
            ast.parse(cand_gold)
            return cand_buggy, cand_gold
        except SyntaxError:
            pass

    # Fallback: insert docstring directly after signature in `declaration`
    prefix = (imp.rstrip() + "\n\n") if imp.strip() and imp.strip() not in decl else ""
    d_norm = decl if decl.endswith("\n") else (decl + "\n")
    if docstring and docstring.splitlines()[0].strip() not in d_norm:
        safe_doc = docstring.replace('"""', "'" * 3)
        doc_lines = ['    """'] + [f"    {ln}" if ln.strip() else "" for ln in safe_doc.splitlines()] + ['    """']
        hdr = prefix + d_norm + "\n".join(doc_lines) + "\n"
    else:
        hdr = prefix + d_norm
    return hdr + buggy_body, hdr + gold_body


def _build_hidden_test_module(entry_point: str, test_setup: str, test_code: str) -> str:
    """Build hidden unittest module with dynamic check() arity inspection and regex check-call strip."""
    body_lines = [ln for ln in test_code.splitlines() if not _TRAILING_CHECK_RE.match(ln)]
    cleaned = "\n".join(body_lines).rstrip()
    lines = [
        "import inspect",
        "import unittest",
        "import solution",
        f"from solution import {entry_point}",
        "",
    ]
    if test_setup.strip():
        lines.append(test_setup.rstrip())
        lines.append("")
    if "def check(" in cleaned:
        lines.append(cleaned)
        lines.append("")
        lines.append("class HumanEvalFixHiddenTest(unittest.TestCase):")
        lines.append("    def test_canonical_suite(self):")
        lines.append(f"        fn = getattr(solution, {entry_point!r})")
        lines.append("        params = inspect.signature(check).parameters")
        lines.append("        if len(params) == 0:")
        lines.append("            check()")
        lines.append("        else:")
        lines.append("            check(fn)")
    else:
        lines.append("class HumanEvalFixHiddenTest(unittest.TestCase):")
        lines.append("    def test_canonical_suite(self):")
        for ln in cleaned.splitlines():
            lines.append("        " + ln)
    lines.append("")
    return "\n".join(lines)


def check_hefix_runner_hygiene(tb: str, *, allow_empty: bool = False) -> list[str]:
    if not tb.strip():
        return [] if allow_empty else ["empty_traceback"]
    errs = [f"bad:{m}" for m in ("No module named 'solution'", "No module named 'smoke_test'", "Failed to import test module", "_FailedTest") if m in tb]
    low = tb.lower()
    if "c:/users/" in low or "c:\\users\\" in low or "<host>" in low:
        errs.append("leaked_user_path")
    bp = str(sys.base_prefix).replace("\\", "/").rstrip("/").lower()
    if bp and bp in low:
        errs.append("leaked_base_prefix")
    if re.search(r'(?:^|[\s"\'(])[A-Za-z]:/(?!/)', tb):
        errs.append("leaked_drive_path")
    return errs


def _capture_example_traceback(buggy_src: str, entry_point: str, example_test: str, test_setup: str = "") -> str:
    if not example_test.strip():
        return ""
    with tempfile.TemporaryDirectory(prefix="hefix_ex_") as td:
        outer = Path(td)
        root = outer / "repo"
        root.mkdir(parents=True, exist_ok=True)
        (root / "solution.py").write_bytes(buggy_src.replace("\r\n", "\n").encode("utf-8"))
        setup_blk = (test_setup.rstrip() + "\n") if test_setup.strip() else ""
        runner_src = (
            "import inspect, sys\nsys.path.insert(0, sys.argv[1])\nimport solution\n"
            f"from solution import {entry_point}\n"
            + setup_blk
            + example_test.rstrip() + "\n"
            + (
                f"if 'check' in globals() and callable(check):\n"
                f"    check() if len(inspect.signature(check).parameters) == 0 else check(getattr(solution, {entry_point!r}))\n"
                if "def check(" in example_test and not any(_TRAILING_CHECK_RE.match(ln) for ln in example_test.splitlines())
                else ""
            )
        )
        rp = outer / "_ex_runner.py"
        rp.write_bytes(runner_src.replace("\r\n", "\n").encode("utf-8"))
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "TEMP", "TMP"):
            if k in os.environ:
                env[k] = os.environ[k]
        try:
            proc = subprocess.run([sys.executable, "-I", "-B", str(rp), str(root)], cwd=str(root), env=env, capture_output=True, text=True, timeout=2.0)
        except subprocess.TimeoutExpired:
            return "TimeoutExpired while running example_test on unpatched solution.py"
        if proc.returncode == 0:
            return ""
        tb = sanitize_traceback_paths((proc.stderr or proc.stdout).strip(), root, outer)
        lines = tb.splitlines()
        ftb = "\n".join(lines[-16:]) if len(lines) > 16 else tb
        errs = check_hefix_runner_hygiene(ftb, allow_empty=False)
        if errs:
            raise RuntimeError(f"HumanEvalFix runner hygiene failed ({errs}):\n{ftb}")
        return ftb

def _render_hefix_prompt(
    item_id: str,
    bug_type: str,
    failure_symptoms: str,
    entry_point: str,
    buggy_src: str,
    example_test: str,
    example_tb: str,
) -> str:
    parts = [
        SYSTEM_CONTRACT_CODE_PATCH.rstrip(),
        "",
        f"# Issue Report ({item_id} | ood_real / humanevalfix | {bug_type})",
        f"Fix the bug in `solution.py` (entry point `{entry_point}`) so it satisfies its specification docstring and all tests.",
        f"Reported failure symptom: {failure_symptoms or 'incorrect output on edge cases'}.",
        "",
        "## Editable Target Files (emit one ```python block with `# FILE: solution.py` on line 1)",
        "- `solution.py`",
        "",
    ]
    if example_test.strip():
        parts.extend(
            [
                "## Example / Smoke Check (read-only)",
                "```python",
                example_test.rstrip(),
                "```",
                "",
            ]
        )
    if example_tb.strip():
        parts.extend(
            [
                "## Captured Failing Traceback (unpatched `solution.py`)",
                "```text",
                example_tb.rstrip(),
                "```",
                "",
            ]
        )
    parts.extend(
        [
            "## Repository Files",
            "### File: `solution.py` [EDITABLE]",
            "```python",
            buggy_src.rstrip(),
            "```",
            "",
        ]
    )
    return "\n".join(parts)


def _load_shard_rows(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        return pq.read_table(path).to_pylist()
    raw = path.read_bytes()
    text_bytes = gzip.decompress(raw) if path.name.endswith(".gz") else raw
    return [json.loads(ln) for ln in text_bytes.decode("utf-8").splitlines() if ln.strip()]


def ingest_humanevalfix(
    out_dir: Path,
    *,
    revision: str | None = None,
    local_file: Path | None = None,
    probe_count: int = 40,
    seed: int = 20261205,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_rev = revision or "main"
    source_files: list[str] = []
    source_file_sha256: dict[str, str] = {}
    rows: list[dict[str, Any]] = []

    if local_file is not None:
        source_files = [local_file.name]
        source_file_sha256[local_file.name] = _sha256_bytes(local_file.read_bytes())
        rows = _load_shard_rows(local_file)
    else:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        info = api.repo_info(HEPACK_REPO, repo_type="dataset", revision=revision)
        resolved_rev = info.sha
        files = api.list_repo_files(HEPACK_REPO, repo_type="dataset", revision=resolved_rev)
        cand = sorted(f for f in files if f.lower().startswith("python/") and f.endswith(".parquet"))
        if not cand:
            cand = sorted(f for f in files if "python" in f.lower() and f.endswith((".jsonl", ".jsonl.gz")))
        if not cand:
            raise RuntimeError(f"Could not locate python humanevalpack shards in {HEPACK_REPO}: {files[:20]}")
        source_files = cand
        for rel in cand:
            cp = Path(hf_hub_download(repo_id=HEPACK_REPO, filename=rel, repo_type="dataset", revision=resolved_rev))
            source_file_sha256[rel] = _sha256_bytes(cp.read_bytes())
            rows.extend(_load_shard_rows(cp))

    def _process_row(row: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, str] | None]:
        tid = str(row["task_id"]).replace("/", "_")
        entry_point = str(row["entry_point"])
        test_setup = str(row.get("test_setup") or "")
        test_code = str(row.get("test") or "")
        example_test = str(row.get("example_test") or "")
        docstring = str(row.get("docstring") or "").strip()
        bug_type = str(row.get("bug_type") or "unknown").strip().lower().replace(" ", "_")
        symptoms = str(row.get("failure_symptoms") or "").strip()

        if not test_code.strip() or not str(row.get("buggy_solution") or "").strip() or not str(row.get("canonical_solution") or "").strip():
            return None, {"task_id": tid, "reason": "missing_code_or_test"}

        buggy_src, gold_src = _assemble_solution_pair(row)
        if docstring:
            first_doc_line = next((ln.strip() for ln in docstring.splitlines() if ln.strip()), "")
            if first_doc_line and first_doc_line not in buggy_src:
                return None, {"task_id": tid, "reason": "docstring_missing_after_assembly"}

        example_tb = _capture_example_traceback(buggy_src, entry_point, example_test, test_setup)
        item_id = f"hefix-{tid}"
        prompt = _render_hefix_prompt(item_id, bug_type, symptoms, entry_point, buggy_src, example_test, example_tb)
        bad_subs = find_banned_prompt_substrings(prompt)
        if bad_subs:
            return None, {"task_id": tid, "reason": f"banned_parser_substring:{','.join(bad_subs)}"}
        est_tok = _est_tokens(prompt)
        if est_tok > MAX_EST_PROMPT_TOKENS:
            return None, {"task_id": tid, "reason": f"prompt_gt_cap:{est_tok}"}

        hidden_tests = _build_hidden_test_module(entry_point, test_setup, test_code)
        gold_content = format_patch_blocks({"solution.py": gold_src})

        item: dict[str, Any] = {
            "item_id": item_id,
            "suite": "ood_real",
            "band": "OOD",
            "subsplit": f"humanevalfix_{bug_type}",
            "domain": "humanevalfix_python",
            "verifier_mode": "code_patch",
            "editable_files": ["solution.py"],
            "repo_files": {"solution.py": buggy_src},
            "hidden_tests": hidden_tests,
            "expected_min_tests": 1,
            "prompt": prompt,
            "est_prompt_tokens": est_tok,
            "gold_content": gold_content,
            "bug_type": bug_type,
            "has_docstring": bool(docstring),
            "has_example_traceback": bool(example_tb),
            "example_traceback": example_tb,
        }

        v_gold = verify_completion(item, gold_content)
        if not v_gold.passed:
            return None, {"task_id": tid, "reason": f"gold_fail:{v_gold.reason_code}"}

        v_buggy = run_isolated_unittest(repo_files={"solution.py": buggy_src}, patched_files={}, hidden_tests_src=hidden_tests, expected_min_tests=1)
        if v_buggy.passed:
            return None, {"task_id": tid, "reason": "buggy_unexpectedly_passed"}
        return item, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_process_row, rows))

    kept = sorted([it for it, _ in results if it is not None], key=lambda x: x["item_id"])
    excluded = sorted([ex for _, ex in results if ex is not None], key=lambda x: x["task_id"])
    by_bug_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with_docstrings = sum(1 for it in kept if it["has_docstring"])
    with_tracebacks = sum(1 for it in kept if it["has_example_traceback"])
    for it in kept:
        by_bug_type[it["bug_type"]].append(it)

    rng = random.Random(seed)
    pools = {bt: sorted(lst, key=lambda x: x["item_id"]) for bt, lst in sorted(by_bug_type.items())}
    for lst in pools.values():
        rng.shuffle(lst)
    probe_items: list[dict[str, Any]] = []
    bt_keys = sorted(pools.keys())
    while len(probe_items) < min(probe_count, len(kept)):
        progressed = False
        for bt in bt_keys:
            if pools[bt] and len(probe_items) < probe_count:
                probe_items.append(pools[bt].pop())
                progressed = True
        if not progressed:
            break
    probe_items.sort(key=lambda x: x["item_id"])

    c_by_bt = defaultdict(list)
    for it in probe_items: c_by_bt[it["bug_type"]].append(it)
    c_sel = []
    while len(c_sel) < min(20, len(probe_items)):
        prog = False
        for bt in sorted(c_by_bt):
            if c_by_bt[bt] and len(c_sel) < 20: c_sel.append(c_by_bt[bt].pop(0)); prog = True
        if not prog: break
    canary_items = sorted(c_sel, key=lambda x: x["item_id"])
    items_raw = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in kept).encode("utf-8")
    probe_raw = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in probe_items).encode("utf-8")
    canary_raw = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in canary_items).encode("utf-8")
    (out_dir / "items.jsonl").write_bytes(items_raw); (out_dir / "items_probe.jsonl").write_bytes(probe_raw); (out_dir / "items_canary.jsonl").write_bytes(canary_raw)
    items_sha, probe_sha, canary_sha = _sha256_bytes(items_raw), _sha256_bytes(probe_raw), _sha256_bytes(canary_raw)
    manifest = {
        "suite": "ood_real", "task": "nemotron_code_patch_v2", "source_repo": HEPACK_REPO, "source_file": source_files[0], "source_files": source_files,
        "source_license": "MIT", "source_revision": resolved_rev, "source_file_sha256": source_file_sha256, "total_source_rows": len(rows),
        "count": len(kept), "with_docstrings": with_docstrings, "with_example_tracebacks": with_tracebacks, "probe_count": len(probe_items), "canary_count": len(canary_items),
        "bug_type_counts": {k: len(v) for k, v in sorted(by_bug_type.items())}, "probe_bug_type_counts": dict(sorted(Counter(x["bug_type"] for x in probe_items).items())),
        "canary_bug_type_counts": dict(sorted(Counter(x["bug_type"] for x in canary_items).items())), "excluded_count": len(excluded), "excluded_sample": excluded[:20],
        "max_est_prompt_tokens": max((x["est_prompt_tokens"] for x in kept), default=0), "dataset_sha256": items_sha, "probe_sha256": probe_sha, "canary_sha256": canary_sha,
        "files": {"items.jsonl": items_sha, "items_probe.jsonl": probe_sha, "items_canary.jsonl": canary_sha},
    }

    m_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "MANIFEST.json").write_bytes(m_raw)
    manifest["manifest_sha256"] = _sha256_bytes(m_raw)
    return manifest

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ingest bigcode/humanevalpack Python humanevalfix (MIT) under code_patch contract.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--local-file", type=Path, default=None)
    ap.add_argument("--probe-count", type=int, default=40)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args(argv)
    m = ingest_humanevalfix(
        args.out_dir,
        revision=args.revision,
        local_file=args.local_file,
        probe_count=args.probe_count,
        seed=args.seed,
    )
    print(json.dumps(m, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
