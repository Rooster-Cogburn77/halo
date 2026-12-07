"""Parametric multi-file Python bug-fix generator for nemotron_code_patch_v1 ($0, stdlib-only).

Anti-memorization architecture:
- 6 train/dev/probe engineering families:
    mvcc_ledger, dag_scheduler, frame_codec, interval_cron, range_index, rate_circuit
- 2 strictly unseen held-out eval-only families (Stage-4 fresh_unseen):
    lru_ttl_cache, expr_planner
- Per-item structural & behavioral diversity (breaks verbatim gold memorization):
    * 4 behavioral implementation variants per family (directly changing gold editable code)
    * Multiple realistic package skins per family
    * Sampled subsets of 2 (B1), 3 (B2), or 4 (B3) plausible bugs from a 6-bug bank per family
    * ZERO unused imports in any buggy editable file (AST-verified at generation time)
    * ZERO synthetic filler modules and ZERO leaked fix snippets in read-only docstrings
- Every generated item executes:
    1. Real failing smoke test(s) against the unpatched repo -> authentic traceback(s) in prompt
    2. Full hidden unittest suite against gold patch -> MUST pass 100%
    3. Full hidden unittest suite against unpatched repo -> MUST fail 100%
    4. Optional per-bug non-triviality check (every injected bug individually fails hidden tests)
    5. Zero banned parser-trigger substrings & prompt cap <= 6,144 est tokens
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from code_patch_verifier import (
    find_banned_prompt_substrings,
    format_patch_blocks,
    run_isolated_unittest,
    verify_completion,
)

MAX_EST_PROMPT_TOKENS = 1800
MAX_EST_PROMPT_TOKENS_BY_BAND = {"B1": 1800, "B2": 1800, "B3": 2150}
TRAIN_FAMILIES = (
    "mvcc_ledger",
    "dag_scheduler",
    "frame_codec",
    "interval_cron",
    "range_index",
    "rate_circuit",
)
UNSEEN_EVAL_FAMILIES = (
    "lru_ttl_cache",
    "expr_planner",
    "lease_queue",
)
ALL_FAMILIES = TRAIN_FAMILIES + UNSEEN_EVAL_FAMILIES
BANDS = ("B1", "B2", "B3")

SYSTEM_CONTRACT_CODE_PATCH = """Fix ALL bugs in Editable Files per contract.
1. Answer ONLY ```python block(s) with `# FILE: <path>` on line 1 (complete file).
2. Edit ONLY Editable Files; no eval/exec/os/sys/IO/network/broad-except.
3. Think concisely; do not draft full files in thinking.
"""


def _est_tokens(text: str) -> int:
    return (len(text) * 2) // 7


def find_unused_imports(src: str) -> list[str]:
    """AST check ensuring zero neon-sign unused imports exist in any generated file."""
    tree = ast.parse(src)
    imported: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                imported[name] = getattr(node, "lineno", 0)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "__future__":
                continue
            for alias in node.names:
                if alias.name == "*":
                    continue
                name = alias.asname or alias.name
                imported[name] = getattr(node, "lineno", 0)

    used_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used_names.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Forward type annotations under `from __future__ import annotations`
            for tok in imported:
                if tok in node.value:
                    used_names.add(tok)
    return sorted(name for name in imported if name not in used_names)


_SMOKE_RUNNER_SRC = """import io, json, sys, unittest
from pathlib import Path
repo_dir, result_path = sys.argv[1], Path(sys.argv[2])
sys.path.insert(0, repo_dir)
import smoke_test as mod
buf = io.StringIO()
res = unittest.TextTestRunner(stream=buf, verbosity=2).run(unittest.TestLoader().loadTestsFromModule(mod))
result_path.write_text(json.dumps({"tests_run": res.testsRun, "was_successful": bool(res.wasSuccessful()), "output": buf.getvalue()}, sort_keys=True), encoding="utf-8")
raise SystemExit(0 if res.wasSuccessful() else 1)
"""


def sanitize_traceback_paths(text: str, repo_root: Path | str, runner_root: Path | str | None = None) -> str:
    out = text.replace("\r\n", "\n").replace("\r", "\n").replace("\\", "/")
    rs = str(repo_root).replace("\\", "/").rstrip("/")
    if rs:
        out = re.sub(re.escape(rs), "/repo", out, flags=re.IGNORECASE)
    if runner_root is not None:
        rr = str(runner_root).replace("\\", "/").rstrip("/")
        if rr:
            out = re.sub(re.escape(rr), "/runner", out, flags=re.IGNORECASE)
    roots = []
    for c in (os.path.dirname(os.__file__), sys.base_prefix, sys.prefix, sys.exec_prefix, os.path.dirname(sys.executable)):
        cs = str(c).replace("\\", "/").rstrip("/")
        if cs and cs not in roots:
            roots.append(cs)
    for sr in sorted(roots, key=len, reverse=True):
        out = re.sub(re.escape(sr), "<stdlib>", out, flags=re.IGNORECASE)
    return re.sub(r"[A-Za-z]:/Users/[^/\s\"']+", "<host>", out, flags=re.IGNORECASE)


def find_traceback_hygiene_errors(tb: str, *, allow_empty: bool = False) -> list[str]:
    if not tb.strip():
        return [] if allow_empty else ["empty_traceback"]
    errs = [f"bad:{m}" for m in ("ModuleNotFoundError", "Failed to import test module", "_FailedTest", "No module named 'smoke_test'", "No module named 'solution'") if m in tb]
    low = tb.lower()
    if "c:/users/" in low or "c:\\users\\" in low or "<host>" in low:
        errs.append("leaked_user_path")
    bp = str(sys.base_prefix).replace("\\", "/").rstrip("/").lower()
    if bp and bp in low:
        errs.append("leaked_base_prefix")
    if re.search(r'(?:^|[\s"\'\(])[A-Za-z]:/(?!/)', tb):
        errs.append("leaked_drive_path")
    return errs


def _run_smoke_traceback(repo_files: dict[str, str], smoke_src: str, timeout_s: float = 5.0) -> str:
    with tempfile.TemporaryDirectory(prefix="nemotron_smoke_") as td:
        outer = Path(td)
        root = outer / "repo"
        root.mkdir(parents=True, exist_ok=True)
        for rel, text in repo_files.items():
            fp = root / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
        (root / "smoke_test.py").write_bytes(smoke_src.replace("\r\n", "\n").encode("utf-8"))
        runner_path, result_path = outer / "_smoke_runner.py", outer / "_smoke_res.json"
        runner_path.write_bytes(_SMOKE_RUNNER_SRC.encode("utf-8"))
        env = {"PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
        for k in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATH", "TEMP", "TMP"):
            if k in os.environ:
                env[k] = os.environ[k]
        proc = subprocess.run([sys.executable, "-I", "-B", str(runner_path), str(root), str(result_path)], cwd=str(root), env=env, capture_output=True, text=True, timeout=timeout_s)
        if not result_path.is_file():
            raise RuntimeError(f"Smoke runner crashed (rc={proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        pl = json.loads(result_path.read_text(encoding="utf-8"))
        if pl.get("was_successful") or proc.returncode == 0 or int(pl.get("tests_run", 0)) < 1:
            raise RuntimeError(f"Smoke test invalid outcome (tests={pl.get('tests_run')}):\n{pl.get('output', '')}")
        comb = sanitize_traceback_paths(str(pl.get("output") or ""), root, outer).strip()
        lines = [(ln[:217] + "..." if len(ln) > 220 else ln) for ln in comb.splitlines() if ln.strip() and not set(ln.strip()) <= set("~^=-") and not ln.startswith(("Ran ", "FAILED (")) and not ln.endswith(("... FAIL", "... ERROR"))]
        if len(lines) > 7:
            lines = lines[:2] + ["..."] + lines[-4:]
        tb = "\n".join(lines)
        errs = find_traceback_hygiene_errors(tb, allow_empty=False)
        if errs:
            raise RuntimeError(f"Smoke traceback hygiene failed ({errs}):\n{tb}")
        return tb


def _format_prompt(
    item_id: str, family: str, band: str, task_summary: str,
    editable_files: list[str], repo_files: dict[str, str],
    smoke_test_src: str, smoke_traceback: str,
) -> str:
    parts = [
        SYSTEM_CONTRACT_CODE_PATCH.rstrip(),
        f"\n# {item_id} ({family} | {band})\n{task_summary.strip()}",
        "\nEditable Files: " + ", ".join(f"`{ef}`" for ef in editable_files),
        "\n## Smoke Test (`smoke_test.py`)\n```python\n" + smoke_test_src.rstrip() + "\n```",
        "\n## Failing Traceback\n```text\n" + smoke_traceback.rstrip() + "\n```",
        "\n## Repository Files",
    ]
    ordered = sorted(
        p for p in repo_files
        if p not in editable_files
        and not (p.endswith("/__init__.py") and len(repo_files[p].strip()) < 60)
        and not (band != "B3" and p.endswith(("/escape.py", "/parser.py", "/cache.py", "/sliding_window.py")))
    ) + list(editable_files)
    for rel in ordered:
        tag = "EDITABLE" if rel in editable_files else "READ-ONLY"
        parts.append(f"### `{rel}` [{tag}]\n```python\n{repo_files[rel].rstrip()}\n```")
    return "\n".join(parts).rstrip() + "\n"


def _apply_mutations(gold_src: str, mutations: list[tuple[str, str, str]]) -> str:
    src = gold_src
    for name, old, new in mutations:
        if old not in src:
            raise RuntimeError(f"Bug mutation {name!r} target not found in gold source")
        if src.count(old) != 1:
            raise RuntimeError(f"Bug mutation {name!r} target not unique ({src.count(old)} matches)")
        src = src.replace(old, new, 1)
    return src


def _choose_bug_subset(
    rng: random.Random,
    primary_bank: list[tuple[str, str, str]],
    secondary_bank: list[tuple[str, str, str]],
    band: str,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """B1=2 bugs (1 smoke + 1 hidden invariant), B2=3 bugs (1 smoke + 2 hidden invariants),
    B3=3 bugs across 2 editable files (1 smoke + 1 hidden primary + 1 subtle cross-file secondary)."""
    smoke_bug = rng.choice(primary_bank[:2])
    hidden_pool = list(primary_bank[2:])
    if band == "B1":
        return [smoke_bug, rng.choice(hidden_pool)], []
    if band == "B2":
        return [smoke_bug] + rng.sample(hidden_pool, 2), []
    return [smoke_bug, rng.choice(hidden_pool)], [rng.choice(secondary_bank)]


# =============================================================================
# FAMILY 1: mvcc_ledger (MVCC Snapshot Isolation, Savepoints, SSI/WW, GC & WAL)
# =============================================================================
def _build_mvcc_ledger(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["mvcc_acct", "mvcc_vault", "mvcc_ledger"])
    conflict_mode = rng.choice(["write_write", "ssi_read_write"])
    savepoint_mode = rng.choice(["pop_on_rollback", "keep_on_rollback"])
    keep_tomb_wm = rng.choice([True, False])
    max_key_len, max_val_abs = rng.choice([24, 32, 48]), rng.choice([10_000, 50_000])
    c_doc = "ssi_read_write: writes|reads if writes" if conflict_mode == "ssi_read_write" else "write_write: writes"
    sp_doc = "keep_on_rollback: keep name" if savepoint_mode == "keep_on_rollback" else "pop_on_rollback: pop name"
    wal_doc = "\n5. WAL: replay committed by (commit_ts,tid); skip aborted." if band == "B3" else ""
    types_spec = f'''\"\"\"MVCC ({pkg}): 1.Vis: staged private; committed iff commit_ts<=snap_ts & tid not in inflight; DELETED->None.
2.SP: dup->SavepointError; restore exact snap, drop later ({sp_doc}).
3.Conflict ({c_doc}): commit_ts>snap_ts or tid in inflight->abort+WriteConflictError.
4.GC: wm=min(active snaps) else _ts; keep >wm + newest <=wm; drop base tombstone iff no active & not KEEP_TOMBSTONE_AT_WATERMARK.{wal_doc}
\"\"\"
DELETED = object()
MAX_KEY_LEN, MAX_VALUE_ABS = {max_key_len}, {max_val_abs}
CONFLICT_MODE, SAVEPOINT_MODE, KEEP_TOMBSTONE_AT_WATERMARK = "{conflict_mode}", "{savepoint_mode}", {keep_tomb_wm!r}
class LedgerError(Exception): pass
class WriteConflictError(LedgerError): pass
class TransactionClosedError(LedgerError): pass
class SavepointError(LedgerError): pass
class ValidationError(LedgerError): pass

class Version:
    def __init__(self, key, value, tid, commit_ts):
        self.key, self.value, self.tid, self.commit_ts = key, value, tid, commit_ts

class Transaction:
    def __init__(self, tid, snap_ts, inflight):
        self.tid, self.snap_ts, self.inflight = tid, snap_ts, inflight
        self.writes, self.reads, self.sp = {{}}, set(), []

def validate_key(k):
    if not isinstance(k, str) or not k or len(k) > MAX_KEY_LEN or any(c.isspace() for c in k):
        raise ValidationError(k)
    return k

def validate_value(v):
    if v is DELETED or (not isinstance(v, bool) and isinstance(v, (int, float)) and abs(v) <= MAX_VALUE_ABS) or (isinstance(v, str) and len(v) <= 128):
        return v
    raise ValidationError(v)
'''

    wal_gold = f'''\"\"\"Write-ahead log recorder and crash-recovery replayer.\"\"\"
from __future__ import annotations
from typing import Any
from {pkg}.types_spec import DELETED, Version

class WriteAheadLog:
    def __init__(self) -> None:
        self.log = []
    def append_begin(self, tid: int, ts: int) -> None:
        self.log.append(("BEGIN", tid, ts))
    def append_write(self, tid: int, key: str, value: Any) -> None:
        self.log.append(("DELETE" if value is DELETED else "PUT", tid, key, value))
    def append_commit(self, tid: int, commit_ts: int) -> None:
        self.log.append(("COMMIT", tid, commit_ts))
    def append_abort(self, tid: int) -> None:
        self.log.append(("ABORT", tid))
    def replay_versions(self) -> tuple[dict[str, list[Version]], int]:
        staged, committed, aborted = {{}}, [], set()
        for rec in self.log:
            op, tid = rec[0], int(rec[1])
            if op == "BEGIN":
                staged[tid] = {{}}
            elif op in ("PUT", "DELETE"):
                staged.setdefault(tid, {{}})[rec[2]] = DELETED if op == "DELETE" else rec[3]
            elif op == "ABORT":
                aborted.add(tid)
                staged.pop(tid, None)
            elif op == "COMMIT" and tid not in aborted:
                committed.append((int(rec[2]), tid))
        committed.sort(key=lambda pair: (pair[0], pair[1]))
        versions, max_ts = {{}}, 0
        for cts, tid in committed:
            max_ts = max(max_ts, cts)
            for key, val in sorted(staged.get(tid, {{}}).items()):
                versions.setdefault(key, []).append(Version(key, val, tid, cts))
        return versions, max_ts
'''

    sp_slice_expr = "tx.sp[: pos + 1]" if savepoint_mode == "keep_on_rollback" else "tx.sp[:pos]"
    conflict_keys_expr = "(set(tx.writes) | tx.reads) if tx.writes else set()" if conflict_mode == "ssi_read_write" else "set(tx.writes)"
    mvcc_gold = f'''from {pkg} import types_spec as T

class MVCCLedger:
    def __init__(self):
        self._versions, self._active, self._nid, self._ts = {{}}, {{}}, 1, 0

    def _tx(self, tid):
        if tid not in self._active:
            raise T.TransactionClosedError(tid)
        return self._active[tid]

    def begin(self):
        tid = self._nid
        self._nid += 1
        self._active[tid] = T.Transaction(tid, self._ts, frozenset(self._active))
        return tid

    def get(self, tid, key):
        tx = self._tx(tid)
        T.validate_key(key)
        tx.reads.add(key)
        if key in tx.writes:
            return None if tx.writes[key] is T.DELETED else tx.writes[key]
        vis = [v for v in self._versions.get(key, []) if v.commit_ts <= tx.snap_ts and v.tid not in tx.inflight]
        val = max(vis, key=lambda v: v.commit_ts).value if vis else T.DELETED
        return None if val is T.DELETED else val

    def put(self, tid, key, value):
        self._tx(tid).writes[T.validate_key(key)] = T.validate_value(value)

    def delete(self, tid, key):
        self._tx(tid).writes[T.validate_key(key)] = T.DELETED

    def savepoint(self, tid, name):
        tx = self._tx(tid)
        if any(n == name for n, _ in tx.sp):
            raise T.SavepointError(name)
        tx.sp.append((name, dict(tx.writes)))

    def rollback_to(self, tid, name):
        tx = self._tx(tid)
        pos = next((i for i, (n, _) in enumerate(tx.sp) if n == name), -1)
        if pos < 0:
            raise T.SavepointError(name)
        snap = tx.sp[pos][1]
        tx.writes = dict(snap)
        tx.sp = {sp_slice_expr}

    def abort(self, tid):
        self._tx(tid)
        del self._active[tid]

    def commit(self, tid):
        tx = self._tx(tid)
        ckeys = {conflict_keys_expr}
        for key in ckeys:
            for ver in self._versions.get(key, []):
                if ver.commit_ts > tx.snap_ts or ver.tid in tx.inflight:
                    self.abort(tid)
                    raise T.WriteConflictError(key)
        self._ts += 1
        for k, v in sorted(tx.writes.items()):
            self._versions.setdefault(k, []).append(T.Version(k, v, tid, self._ts))
        del self._active[tid]
        return self._ts

    def gc_versions(self):
        snaps = [t.snap_ts for t in self._active.values()]
        wm = min(snaps) if snaps else self._ts
        pruned = 0
        for key, chain in list(self._versions.items()):
            kept = [v for v in chain if v.commit_ts > wm]
            old = [v for v in chain if v.commit_ts <= wm]
            if old:
                base = max(old, key=lambda v: v.commit_ts)
                drop = (not snaps) and (base.value is T.DELETED) and (not T.KEEP_TOMBSTONE_AT_WATERMARK)
                if not drop:
                    kept.append(base)
            pruned += len(chain) - len(kept)
            if kept:
                self._versions[key] = sorted(kept, key=lambda v: v.commit_ts)
            else:
                del self._versions[key]
        return pruned
'''

    primary_bank = [
        ("vis_off_by_one", "        vis = [v for v in self._versions.get(key, []) if v.commit_ts <= tx.snap_ts and v.tid not in tx.inflight]", "        vis = [v for v in self._versions.get(key, []) if v.commit_ts < tx.snap_ts and v.tid not in tx.inflight]"),
        ("sp_merge_instead_of_replace", "        tx.writes = dict(snap)", "        tx.writes.update(snap)"),
        ("sp_wrong_stack_trim", f"        tx.sp = {sp_slice_expr}", "        tx.sp.pop(pos)"),
        ("conflict_miss_read_or_future", f"        ckeys = {conflict_keys_expr}\n        for key in ckeys:\n            for ver in self._versions.get(key, []):\n                if ver.commit_ts > tx.snap_ts or ver.tid in tx.inflight:", "        ckeys = set(tx.writes)\n        for key in ckeys:\n            for ver in self._versions.get(key, []):\n                if ver.commit_ts > self._ts:"),
        ("gc_ignores_active_readers", "        wm = min(snaps) if snaps else self._ts", "        wm = max(snaps) if snaps else self._ts"),
        ("gc_tombstone_flag_inverted", "                drop = (not snaps) and (base.value is T.DELETED) and (not T.KEEP_TOMBSTONE_AT_WATERMARK)", "                drop = (base.value is T.DELETED) and T.KEEP_TOMBSTONE_AT_WATERMARK"),
    ]
    secondary_bank = [
        ("wal_replay_sorts_by_tid_not_commit_ts", "        committed.sort(key=lambda pair: (pair[0], pair[1]))", "        committed.sort(key=lambda pair: pair[1])"),
        ("wal_replay_keeps_aborted", '            elif op == "ABORT":\n                aborted.add(tid)\n                staged.pop(tid, None)', '            elif op == "ABORT":\n                staged.pop(tid, None)'),
    ]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    mvcc_buggy = _apply_mutations(mvcc_gold, prim_muts)
    wal_buggy = _apply_mutations(wal_gold, sec_muts) if sec_muts else wal_gold
    editable = [f"{pkg}/mvcc_store.py"] if band != "B3" else [f"{pkg}/mvcc_store.py", f"{pkg}/wal.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/types_spec.py": types_spec, f"{pkg}/mvcc_store.py": mvcc_buggy}
    gold_files = {f"{pkg}/mvcc_store.py": mvcc_gold}
    if band == "B3":
        repo_files[f"{pkg}/wal.py"], gold_files[f"{pkg}/wal.py"] = wal_buggy, wal_gold
    smoke_src = f'''import unittest
from {pkg}.mvcc_store import MVCCLedger
class SmokeMVCC(unittest.TestCase):
    def test_smoke(self):
        db = MVCCLedger()
        t0 = db.begin(); db.put(t0, "a", 100); db.commit(t0)
        r = db.begin(); self.assertEqual(db.get(r, "a"), 100)
        db.savepoint(r, "s1"); db.put(r, "tmp", 9); db.rollback_to(r, "s1")
        self.assertIsNone(db.get(r, "tmp"))
'''

    hidden_tests = f'''import unittest
from {pkg}.mvcc_store import MVCCLedger
from {pkg}.types_spec import (
    CONFLICT_MODE,
    KEEP_TOMBSTONE_AT_WATERMARK,
    SAVEPOINT_MODE,
    SavepointError,
    TransactionClosedError,
    ValidationError,
    WriteConflictError,
)

BAND = {band!r}


class HiddenMVCCTests(unittest.TestCase):
    def test_01_commit_visible_at_exact_snapshot_ts(self):
        db = MVCCLedger()
        t1 = db.begin()
        db.put(t1, "k1", 42)
        db.commit(t1)
        t2 = db.begin()
        self.assertEqual(db.get(t2, "k1"), 42)

    def test_02_uncommitted_isolated(self):
        db = MVCCLedger()
        t1 = db.begin()
        t2 = db.begin()
        db.put(t1, "secret", 7)
        self.assertIsNone(db.get(t2, "secret"))

    def test_03_concurrent_commit_hidden_from_prior_reader(self):
        db = MVCCLedger()
        t0 = db.begin()
        db.put(t0, "bal", 500)
        db.commit(t0)
        r = db.begin()
        w = db.begin()
        db.put(w, "bal", 999)
        db.commit(w)
        self.assertEqual(db.get(r, "bal"), 500)
        r2 = db.begin()
        self.assertEqual(db.get(r2, "bal"), 999)

    def test_04_read_own_delete_tombstone(self):
        db = MVCCLedger()
        t0 = db.begin()
        db.put(t0, "x", 10)
        db.commit(t0)
        t1 = db.begin()
        db.delete(t1, "x")
        self.assertIsNone(db.get(t1, "x"))
        db.commit(t1)
        t2 = db.begin()
        self.assertIsNone(db.get(t2, "x"))

    def test_05_savepoint_removes_newly_inserted_keys(self):
        db = MVCCLedger()
        t1 = db.begin()
        db.put(t1, "a", 1)
        db.savepoint(t1, "s1")
        db.put(t1, "b", 2)
        db.put(t1, "a", 9)
        db.rollback_to(t1, "s1")
        self.assertEqual(db.get(t1, "a"), 1)
        self.assertIsNone(db.get(t1, "b"))

    def test_06_nested_savepoint_mode_semantics(self):
        db = MVCCLedger()
        t1 = db.begin()
        db.put(t1, "k", 1)
        db.savepoint(t1, "outer")
        db.put(t1, "k", 2)
        db.savepoint(t1, "inner")
        db.delete(t1, "k")
        db.rollback_to(t1, "outer")
        self.assertEqual(db.get(t1, "k"), 1)
        with self.assertRaises(SavepointError):
            db.rollback_to(t1, "inner")
        if SAVEPOINT_MODE == "keep_on_rollback":
            db.put(t1, "k", 77)
            db.rollback_to(t1, "outer")
            self.assertEqual(db.get(t1, "k"), 1)
        else:
            with self.assertRaises(SavepointError):
                db.rollback_to(t1, "outer")

    def test_07_write_write_conflict_detected(self):
        db = MVCCLedger()
        t0 = db.begin()
        db.put(t0, "acct", 10)
        db.commit(t0)
        t1 = db.begin()
        t2 = db.begin()
        db.put(t1, "acct", 20)
        db.commit(t1)
        db.put(t2, "acct", 30)
        with self.assertRaises(WriteConflictError):
            db.commit(t2)
        with self.assertRaises(TransactionClosedError):
            db.get(t2, "acct")

    def test_08_ssi_read_write_conflict_policy(self):
        db = MVCCLedger()
        t0 = db.begin()
        db.put(t0, "x", 1)
        db.put(t0, "y", 1)
        db.commit(t0)
        t1 = db.begin()
        t2 = db.begin()
        self.assertEqual(db.get(t1, "x"), 1)
        db.put(t2, "x", 2)
        db.commit(t2)
        db.put(t1, "y", 9)
        if CONFLICT_MODE == "ssi_read_write":
            with self.assertRaises(WriteConflictError):
                db.commit(t1)
        else:
            db.commit(t1)
            r = db.begin()
            self.assertEqual(db.get(r, "y"), 9)

    def test_09_gc_preserves_oldest_active_reader_over_newer_reader(self):
        db = MVCCLedger()
        t0 = db.begin()
        db.put(t0, "v", 1)
        db.commit(t0)
        old_reader = db.begin()
        w1 = db.begin()
        db.put(w1, "v", 2)
        db.commit(w1)
        new_reader = db.begin()
        w2 = db.begin()
        db.put(w2, "v", 3)
        db.commit(w2)
        db.gc_versions()
        self.assertEqual(db.get(old_reader, "v"), 1)
        self.assertEqual(db.get(new_reader, "v"), 2)

    def test_10_gc_tombstone_retention_flag(self):
        db = MVCCLedger()
        t0 = db.begin()
        db.put(t0, "gone", 5)
        db.commit(t0)
        t1 = db.begin()
        db.delete(t1, "gone")
        db.commit(t1)
        db.gc_versions()
        if KEEP_TOMBSTONE_AT_WATERMARK:
            self.assertIn("gone", db._versions)
        else:
            self.assertNotIn("gone", db._versions)

    def test_11_validation_and_duplicate_savepoint(self):
        db = MVCCLedger()
        t1 = db.begin()
        db.savepoint(t1, "dup")
        with self.assertRaises(SavepointError):
            db.savepoint(t1, "dup")
        with self.assertRaises(ValidationError):
            db.put(t1, "bad key", 1)
        with self.assertRaises(ValidationError):
            db.put(t1, "ok", True)

    def test_12_wal_replay_order_and_abort_exclusion(self):
        if BAND != "B3":
            return
        from {pkg}.wal import WriteAheadLog
        wal = WriteAheadLog()
        wal.append_begin(1, 0)
        wal.append_write(1, "k", 10)
        wal.append_begin(2, 0)
        wal.append_write(2, "k", 20)
        wal.append_commit(2, 1)
        wal.append_commit(1, 2)
        wal.append_begin(3, 2)
        wal.append_write(3, "bad", 99)
        wal.append_abort(3)
        wal.append_commit(3, 3)  # stray commit after abort must be ignored
        versions, max_ts = wal.replay_versions()
        self.assertEqual([v.commit_ts for v in versions["k"]], [1, 2])
        self.assertEqual([v.value for v in versions["k"]], [20, 10])
        self.assertNotIn("bad", versions)
        self.assertEqual(max_ts, 2)
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    reasoning = (
        f"Traced `{pkg}/types_spec.py` and `smoke_test.py` (`CONFLICT_MODE={conflict_mode}`, `SAVEPOINT_MODE={savepoint_mode}`, "
        f"`KEEP_TOMBSTONE_AT_WATERMARK={keep_tomb_wm}`). Found and repaired {len(bug_names)} coupled defects ({', '.join(bug_names)}) "
        f"across `{', '.join(editable)}`. Emitting complete updated file(s)."
    )
    return {
        "family": "mvcc_ledger",
        "band": band,
        "variant_sig": f"{pkg}:{conflict_mode}:{savepoint_mode}:{keep_tomb_wm}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 12,
        "task_summary": (
            f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/types_spec.py`."
        ),
        "gold_reasoning": reasoning,
        "single_mut_checks": [(f"{pkg}/mvcc_store.py", mvcc_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/wal.py", wal_gold, [m]) for m in sec_muts]),
    }


# =============================================================================
# FAMILY 2: dag_scheduler (3-Color Cycles, Priority Heap, Cutoff & Failure Policy)
# =============================================================================
def _build_dag_scheduler(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["dag_flow", "dag_build", "dag_pipe"])
    tie_mode = rng.choice(["priority_desc", "priority_asc"])
    error_cache_mode = rng.choice(["retain_old_cache", "evict_downstream_cache"])
    early_cutoff = rng.choice([True, False])
    tie_p = "higher `priority` first, ties by smaller `nid`" if tie_mode == "priority_desc" else "lower `priority` first, ties by smaller `nid`"
    err_p = "leave failed node & transitive dependents dirty AND evict their cached entries" if error_cache_mode == "evict_downstream_cache" else "leave failed node & transitive dependents dirty without overwriting prior cache"

    spec_py = f'''\"\"\"DAG ({pkg}): 1.Diamonds ok; cycles->CycleError; missing->MissingNodeError. 2.Frontier: {tie_p}.
3.Invalidate marks node+transitive dependents dirty; if EARLY_CUTOFF_ENABLED & parent value_fps match cache, skip+skipped_cutoff.
4.Failure: NodeExecutionError & {err_p}. MemoCache.clear(nid) removes entry.
\"\"\"
import hashlib
TIE_MODE, ERROR_CACHE_MODE, EARLY_CUTOFF_ENABLED = "{tie_mode}", "{error_cache_mode}", {early_cutoff!r}
class DagError(Exception): pass
class CycleError(DagError): pass
class MissingNodeError(DagError): pass
class NodeExecutionError(DagError): pass

class NodeSpec:
    def __init__(self, node_id, deps, fn, priority=0):
        self.node_id, self.deps, self.fn, self.priority = node_id, deps, fn, priority

def val_fp(v):
    return hashlib.sha256(repr(v).encode()).hexdigest()

def dep_fp(dh):
    return val_fp(sorted(dh.items()))

class RunTelemetry:
    def __init__(self):
        self.executed_order, self.skipped_cutoff = [], []

def rev_edges(nodes):
    rev = {{n: [] for n in nodes}}
    for n, sp in nodes.items():
        for d in sp.deps:
            if d not in nodes:
                raise MissingNodeError(d)
            rev[d].append(n)
    return {{n: sorted(ch) for n, ch in rev.items()}}
'''

    cache_gold = f'''from {pkg}.spec import dep_fp, val_fp

class CacheEntry:
    def __init__(self, value, value_fp, dep_fp):
        self.value, self.value_fp, self.dep_fp = value, value_fp, dep_fp

class MemoCache:
    def __init__(self):
        self._entries = {{}}
    def has(self, nid):
        return nid in self._entries
    def get(self, nid):
        return self._entries[nid]
    def put(self, nid, val, dep_hashes):
        self._entries[nid] = CacheEntry(val, val_fp(val), dep_fp(dep_hashes))
    def can_cutoff(self, nid, dep_hashes):
        entry = self._entries.get(nid)
        return entry is not None and entry.dep_fp == dep_fp(dep_hashes)
    def clear(self, nid):
        self._entries.pop(nid, None)
'''

    key_expr = "(-sp.priority, sp.node_id)" if tie_mode == "priority_desc" else "(sp.priority, sp.node_id)"
    evict_block = "                for d in self._downstream(nid):\n                    self.cache.clear(d)\n" if error_cache_mode == "evict_downstream_cache" else ""
    engine_gold = f'''\"\"\"Incremental DAG engine with priority tie-breaking and early cutoff.\"\"\"
from __future__ import annotations
import heapq
from collections import deque
from typing import Any, Callable
from {pkg}.cache import MemoCache
from {pkg} import spec as S

class DagEngine:
    def __init__(self) -> None:
        self._nodes, self._inputs, self._dirty = {{}}, {{}}, set()
        self.cache, self.telemetry = MemoCache(), S.RunTelemetry()

    def add_input(self, nid, value, priority=0):
        self._inputs[nid] = value
        self.add_node(nid, (), lambda _c, n=nid: self._inputs[n], priority)

    def add_node(self, nid: str, deps: list[str] | tuple[str, ...], fn: Callable[[dict[str, Any]], Any], priority: int = 0) -> None:
        self._nodes[nid] = S.NodeSpec(nid, tuple(deps), fn, priority)
        self._dirty.add(nid)

    def _key(self, nid: str) -> tuple[int, str]:
        sp = self._nodes[nid]
        return {key_expr}

    def validate_acyclic(self) -> None:
        col = {{n: 0 for n in self._nodes}}
        def dfs(n):
            col[n] = 1
            for d in self._nodes[n].deps:
                if d not in self._nodes:
                    raise S.MissingNodeError(d)
                if col[d] == 1:
                    raise S.CycleError(d)
                if col[d] == 0:
                    dfs(d)
            col[n] = 2
        for n in sorted(self._nodes):
            if col[n] == 0:
                dfs(n)

    def topological_order(self) -> list[str]:
        self.validate_acyclic()
        rev = S.rev_edges(self._nodes)
        indeg = {{n: len(sp.deps) for n, sp in self._nodes.items()}}
        h = [(self._key(n), n) for n, d in indeg.items() if d == 0]
        heapq.heapify(h)
        order = []
        while h:
            cur = heapq.heappop(h)[1]
            order.append(cur)
            for ch in rev[cur]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    heapq.heappush(h, (self._key(ch), ch))
        return order

    def _downstream(self, nid: str) -> list[str]:
        rev = S.rev_edges(self._nodes)
        seen, out, q = {{nid}}, [nid], deque([nid])
        while q:
            cur = q.popleft()
            for ch in rev[cur]:
                if ch not in seen:
                    seen.add(ch)
                    out.append(ch)
                    q.append(ch)
        return out

    def invalidate(self, nid: str) -> None:
        if nid not in self._nodes:
            raise S.MissingNodeError(nid)
        self._dirty.update(self._downstream(nid))

    def set_input(self, nid: str, value: Any) -> None:
        if nid not in self._inputs:
            raise S.MissingNodeError(nid)
        self._inputs[nid] = value
        self.invalidate(nid)

    def run(self) -> dict[str, Any]:
        order = self.topological_order()
        c = self.cache
        tel = self.telemetry = S.RunTelemetry()
        for nid in order:
            if nid not in self._dirty and c.has(nid):
                continue
            sp = self._nodes[nid]
            dh = {{d: c.get(d).value_fp for d in sp.deps}}
            if S.EARLY_CUTOFF_ENABLED and sp.deps and c.can_cutoff(nid, dh):
                self._dirty.discard(nid)
                tel.skipped_cutoff.append(nid)
                continue
            dv = {{d: c.get(d).value for d in sp.deps}}
            try:
                val = sp.fn(dv)
            except Exception as exc:
{evict_block}                raise S.NodeExecutionError(nid) from exc
            c.put(nid, val, dh)
            self._dirty.discard(nid)
            tel.executed_order.append(nid)
        return {{n: c.get(n).value for n in order}}
'''

    flipped_key = "(sp.priority, sp.node_id)" if tie_mode == "priority_desc" else "(-sp.priority, sp.node_id)"
    primary_bank = [
        ("cycle_confuses_black_visited", '                if col[d] == 1:\n                    raise S.CycleError(d)\n                if col[d] == 0:\n                    dfs(d)', '                if col[d] != 0:\n                    raise S.CycleError(d)\n                dfs(d)'),
        ("topo_priority_direction_flipped", f"        return {key_expr}", f"        return {flipped_key}"),
        ("invalidate_direct_children_only", "        while q:\n            cur = q.popleft()\n            for ch in rev[cur]:\n                if ch not in seen:\n                    seen.add(ch)\n                    out.append(ch)\n                    q.append(ch)", "        cur = q.popleft()\n        for ch in rev[cur]:\n            if ch not in seen:\n                seen.add(ch)\n                out.append(ch)"),
        ("cutoff_ignores_early_cutoff_policy", "            if S.EARLY_CUTOFF_ENABLED and sp.deps and c.can_cutoff(nid, dh):", "            if sp.deps and c.can_cutoff(nid, dh) and (len(sp.deps) > 1 if S.EARLY_CUTOFF_ENABLED else True):"),
        ("failure_cache_or_dirty_bug",
         ("            except Exception as exc:\n                for d in self._downstream(nid):\n                    self.cache.clear(d)\n                raise S.NodeExecutionError" if error_cache_mode == "evict_downstream_cache" else "            try:\n                val = sp.fn(dv)\n            except Exception as exc:"),
         ("            except Exception as exc:\n                raise S.NodeExecutionError" if error_cache_mode == "evict_downstream_cache" else "            self._dirty.discard(nid)\n            try:\n                val = sp.fn(dv)\n            except Exception as exc:")),
    ]
    secondary_bank = [
        ("cache_cutoff_checks_first_parent_only", "        return entry is not None and entry.dep_fp == dep_fp(dep_hashes)", "        first_k = next(iter(sorted(dep_hashes)), '')\n        return entry is not None and bool(first_k) and entry.dep_fp == dep_fp({first_k: dep_hashes[first_k]})"),
        ("cache_clear_noop", "        self._entries.pop(nid, None)", "        if nid not in self._entries:\n            self._entries.pop(nid, None)"),
    ]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    engine_buggy = _apply_mutations(engine_gold, prim_muts)
    cache_buggy = _apply_mutations(cache_gold, sec_muts) if sec_muts else cache_gold
    editable = [f"{pkg}/engine.py"] if band != "B3" else [f"{pkg}/engine.py", f"{pkg}/cache.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/spec.py": spec_py, f"{pkg}/cache.py": cache_buggy, f"{pkg}/engine.py": engine_buggy}
    gold_files = {f"{pkg}/engine.py": engine_gold} | ({f"{pkg}/cache.py": cache_gold} if band == "B3" else {})
    smoke_src = f'''import unittest
from {pkg}.engine import DagEngine
from {pkg}.spec import TIE_MODE
class SmokeDag(unittest.TestCase):
    def test_smoke(self):
        e = DagEngine()
        e.add_input("a", 3, 1)
        e.add_node("b", ["a"], lambda d: d["a"] + 1, 2)
        e.add_node("c", ["a"], lambda d: d["a"] * 2, 10)
        e.add_node("d", ["b", "c"], lambda d: d["b"] + d["c"], 1)
        self.assertEqual(e.topological_order()[1:3], ["c", "b"] if TIE_MODE == "priority_desc" else ["b", "c"])
        self.assertEqual(e.run()["d"], 10)
'''

    hidden_tests = f'''import unittest
from {pkg}.engine import DagEngine
from {pkg}.spec import (
    EARLY_CUTOFF_ENABLED,
    ERROR_CACHE_MODE,
    TIE_MODE,
    CycleError,
    MissingNodeError,
    NodeExecutionError,
)


class HiddenDagTests(unittest.TestCase):
    def _diamond(self):
        eng = DagEngine()
        eng.add_input("a", 4, priority=1)
        eng.add_node("b", ["a"], lambda d: d["a"] % 2, priority=5)
        eng.add_node("c", ["a"], lambda d: d["a"] * 3, priority=10)
        eng.add_node("d", ["b", "c"], lambda d: d["b"] + d["c"], priority=2)
        return eng

    def test_01_diamond_runs_without_false_cycle(self):
        self.assertEqual(self._diamond().run(), {{"a": 4, "b": 0, "c": 12, "d": 12}})

    def test_02_real_cycle_and_self_loop_raise(self):
        eng = DagEngine()
        eng.add_node("x", ["y"], lambda d: d["y"])
        eng.add_node("y", ["x"], lambda d: d["x"])
        with self.assertRaises(CycleError):
            eng.validate_acyclic()
        eng2 = DagEngine()
        eng2.add_node("s", ["s"], lambda d: 1)
        with self.assertRaises(CycleError):
            eng2.topological_order()

    def test_03_missing_dep_raises(self):
        eng = DagEngine()
        eng.add_node("orphan", ["ghost"], lambda d: 1)
        with self.assertRaises(MissingNodeError):
            eng.run()

    def test_04_priority_tiebreak_respects_mode(self):
        eng = DagEngine()
        eng.add_input("r1", 1, priority=20)
        eng.add_input("r2", 2, priority=5)
        eng.add_input("r3", 3, priority=10)
        order = eng.topological_order()
        if TIE_MODE == "priority_desc":
            self.assertEqual(order, ["r1", "r3", "r2"])
        else:
            self.assertEqual(order, ["r2", "r3", "r1"])

    def test_05_transitive_deep_invalidation(self):
        eng = DagEngine()
        eng.add_input("n0", 2)
        eng.add_node("n1", ["n0"], lambda d: d["n0"] + 1)
        eng.add_node("n2", ["n1"], lambda d: d["n1"] * 2)
        eng.add_node("n3", ["n2"], lambda d: d["n2"] + 5)
        self.assertEqual(eng.run()["n3"], 11)
        eng.set_input("n0", 5)
        self.assertEqual(eng.run()["n3"], 17)

    def test_06_clean_rerun_zero_evals(self):
        eng = self._diamond()
        eng.run()
        eng.run()
        self.assertEqual(eng.telemetry.executed_order, [])

    def test_07_early_cutoff_single_parent_policy(self):
        eng = DagEngine()
        eng.add_input("x", 2)
        eng.add_node("parity", ["x"], lambda d: d["x"] % 2)
        eng.add_node("label", ["parity"], lambda d: f"p={{d['parity']}}")
        eng.run()
        eng.set_input("x", 6)
        out = eng.run()
        self.assertEqual(out["label"], "p=0")
        if EARLY_CUTOFF_ENABLED:
            self.assertIn("label", eng.telemetry.skipped_cutoff)
            self.assertNotIn("label", eng.telemetry.executed_order)
        else:
            self.assertIn("label", eng.telemetry.executed_order)

    def test_08_diamond_partial_change_recomputes_join(self):
        eng = self._diamond()
        eng.run()
        eng.set_input("a", 6)
        out = eng.run()
        self.assertEqual(out["d"], 18)
        self.assertIn("d", eng.telemetry.executed_order)

    def test_09_failure_preserves_dirty_and_cache_policy(self):
        flag = {{"boom": False}}
        eng = DagEngine()
        eng.add_input("a", 5)
        eng.add_node("b", ["a"], lambda d: (_ for _ in ()).throw(ValueError("bad")) if flag["boom"] else d["a"] + 1)
        eng.add_node("c", ["b"], lambda d: d["b"] * 10)
        self.assertEqual(eng.run()["c"], 60)
        flag["boom"] = True
        eng.set_input("a", 8)
        with self.assertRaises(NodeExecutionError):
            eng.run()
        if ERROR_CACHE_MODE == "evict_downstream_cache":
            self.assertFalse(eng.cache.has("b"))
            self.assertFalse(eng.cache.has("c"))
        else:
            self.assertTrue(eng.cache.has("b"))
        flag["boom"] = False
        out = eng.run()
        self.assertEqual(out["c"], 90)

    def test_10_disconnected_cycle_raises(self):
        eng = DagEngine()
        eng.add_input("ok", 1)
        eng.add_node("p", ["q"], lambda d: d["q"])
        eng.add_node("q", ["p"], lambda d: d["p"])
        with self.assertRaises(CycleError):
            eng.run()

    def test_11_cache_can_cutoff_checks_all_parents(self):
        eng = DagEngine()
        eng.add_input("x", 1)
        eng.add_input("y", 2)
        eng.add_node("s", ["x", "y"], lambda d: d["x"] + d["y"])
        eng.run()
        hx = eng.cache.get("x").value_fp
        hy = eng.cache.get("y").value_fp
        self.assertTrue(eng.cache.can_cutoff("s", {{"x": hx, "y": hy}}))
        self.assertFalse(eng.cache.can_cutoff("s", {{"x": hx, "y": "mutated"}}))
        eng.cache.clear("s")
        self.assertFalse(eng.cache.has("s"))

    def test_12_invalidate_unknown_raises(self):
        eng = DagEngine()
        with self.assertRaises(MissingNodeError):
            eng.invalidate("unknown")
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    reasoning = (
        f"Audited `{pkg}/{pkg}/spec.py`, and `smoke_test.py` (`TIE_MODE={tie_mode}`, "
        f"`EARLY_CUTOFF_ENABLED={early_cutoff}`, `ERROR_CACHE_MODE={error_cache_mode}`). Repaired {len(bug_names)} coupled defects "
        f"({', '.join(bug_names)}) across `{', '.join(editable)}`. Emitting complete updated file(s)."
    )
    return {
        "family": "dag_scheduler",
        "band": band,
        "variant_sig": f"{pkg}:{tie_mode}:{error_cache_mode}:{early_cutoff}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 12,
        "task_summary": (
            f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/spec.py`."
        ),
        "gold_reasoning": reasoning,
        "single_mut_checks": [(f"{pkg}/engine.py", engine_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/cache.py", cache_gold, [m]) for m in sec_muts]),
    }


# =============================================================================
# FAMILY 3: frame_codec (Streaming Wire Frame Parser, Byte-Stuffing & CRC)
# =============================================================================
def _build_frame_codec(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["wire_link", "pkt_stream", "bus_frame"])
    sync_byte, esc_byte, esc_xor = rng.choice([(0x7E, 0x7D, 0x20), (0xAA, 0x5C, 0x33), (0xC0, 0xDB, 0x55)])
    max_payload, crc_scope, crc_endian = rng.choice([24, 32, 48]), rng.choice(["header_and_payload", "payload_only"]), rng.choice(["big", "little"])
    allow_empty, crc_poly = rng.choice([True, False]), rng.choice([0x1021, 0x8005])
    emp_p = "Zero-length payloads are valid." if allow_empty else "Zero-length payloads are invalid (`length_errors += 1`)."
    sc_p = "header+payload" if crc_scope == "header_and_payload" else "payload only (excluding header)"

    constants_py = f'''\"\"\"Wire codec contract for {pkg}: [SYNC]+stuffed(hdr_2B+payload+crc16_2B)+[SYNC].
1. Header [msg_type, declared_len]: >MAX_PAYLOAD->oversize_errors+=1. {emp_p}
2. CRC-16 (`crc16`) over {sc_p}, `{crc_endian}`-endian.
3. Stuffing: SYNC/ESC->[ESC, b^ESC_XOR]; escapes may split across feed(); trailing ESC->ValueError.
4. Resync: consecutive SYNCs are idle; closing SYNC after bad frame immediately opens next frame.
\"\"\"
from __future__ import annotations
from dataclasses import dataclass

SYNC_BYTE, ESC_BYTE, ESC_XOR = 0x{sync_byte:02X}, 0x{esc_byte:02X}, 0x{esc_xor:02X}
MAX_PAYLOAD, CRC_POLY = {max_payload}, 0x{crc_poly:04X}
CRC_SCOPE, CRC_ENDIAN, ALLOW_EMPTY_PAYLOAD = "{crc_scope}", "{crc_endian}", {allow_empty!r}

@dataclass(frozen=True)
class Frame:
    msg_type: int
    payload: bytes

@dataclass
class DecodeStats:
    frames_ok: int = 0
    crc_errors: int = 0
    length_errors: int = 0
    oversize_errors: int = 0

def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = (((crc << 1) ^ CRC_POLY) if (crc & 0x8000) else (crc << 1)) & 0xFFFF
    return crc
'''

    escape_gold = f'''\"\"\"Byte-stuffing encoder and stateless decoder.\"\"\"
from __future__ import annotations
from {pkg}.constants import ESC_BYTE, ESC_XOR, SYNC_BYTE

def escape_bytes(raw: bytes) -> bytes:
    out = bytearray()
    for b in raw:
        if b == SYNC_BYTE or b == ESC_BYTE:
            out.extend((ESC_BYTE, b ^ ESC_XOR))
        else:
            out.append(b)
    return bytes(out)

def unescape_bytes(stuffed: bytes) -> bytes:
    out, esc = bytearray(), False
    for b in stuffed:
        if esc:
            out.append(b ^ ESC_XOR)
            esc = False
        elif b == ESC_BYTE:
            esc = True
        else:
            out.append(b)
    if esc:
        raise ValueError("dangling escape byte")
    return bytes(out)
'''

    crc_data_expr = "raw[: 2 + declared_len]" if crc_scope == "header_and_payload" else "payload"
    wrong_crc_data_expr = "payload" if crc_scope == "header_and_payload" else "raw[: 2 + declared_len]"
    wrong_endian = "little" if crc_endian == "big" else "big"
    empty_check = "        if declared_len == 0 and not ALLOW_EMPTY_PAYLOAD:\n            self.stats.length_errors += 1\n            return None"
    wrong_empty_check = "        if declared_len == 0 and ALLOW_EMPTY_PAYLOAD:\n            self.stats.length_errors += 1\n            return None"

    decoder_gold = f'''\"\"\"Streaming wire frame decoder with partial-chunk reassembly and resync.\"\"\"
from __future__ import annotations
from {pkg}.constants import (
    ALLOW_EMPTY_PAYLOAD, ESC_BYTE, ESC_XOR, MAX_PAYLOAD, SYNC_BYTE, DecodeStats, Frame, crc16,
)

class StreamDecoder:
    def __init__(self) -> None:
        self._in_frame, self._in_escape = False, False
        self._buf = bytearray()
        self.stats = DecodeStats()

    def _finalize_buffer(self) -> Frame | None:
        if not self._buf:
            return None
        if self._in_escape:
            self.stats.length_errors += 1
            return None
        raw = bytes(self._buf)
        if len(raw) < 4:
            self.stats.length_errors += 1
            return None
        msg_type, declared_len = raw[0], raw[1]
        if declared_len > MAX_PAYLOAD:
            self.stats.oversize_errors += 1
            return None
{empty_check}
        if len(raw) != 2 + declared_len + 2:
            self.stats.length_errors += 1
            return None
        payload = raw[2 : 2 + declared_len]
        recv_crc = int.from_bytes(raw[-2:], "{crc_endian}")
        crc_data = {crc_data_expr}
        if crc16(crc_data) != recv_crc:
            self.stats.crc_errors += 1
            return None
        self.stats.frames_ok += 1
        return Frame(msg_type, payload)

    def feed(self, chunk: bytes) -> list[Frame]:
        frames: list[Frame] = []
        for b in chunk:
            if b == SYNC_BYTE:
                if self._in_frame and self._buf:
                    frame = self._finalize_buffer()
                    if frame is not None:
                        frames.append(frame)
                self._buf.clear()
                self._in_escape = False
                self._in_frame = True
                continue
            if not self._in_frame:
                continue
            if self._in_escape:
                self._buf.append(b ^ ESC_XOR)
                self._in_escape = False
            elif b == ESC_BYTE:
                self._in_escape = True
            else:
                self._buf.append(b)
        return frames
'''

    primary_bank = [
        ("split_escape_reset", "    def feed(self, chunk: bytes) -> list[Frame]:\n        frames: list[Frame] = []", "    def feed(self, chunk: bytes) -> list[Frame]:\n        self._in_escape = False\n        frames: list[Frame] = []"),
        ("max_payload_off_by_one", "        if declared_len > MAX_PAYLOAD:", "        if declared_len >= MAX_PAYLOAD:"),
        ("empty_payload_policy_wrong", empty_check, wrong_empty_check),
        ("resync_exits_frame_on_error", "                if self._in_frame and self._buf:\n                    frame = self._finalize_buffer()\n                    if frame is not None:\n                        frames.append(frame)\n                self._buf.clear()\n                self._in_escape = False\n                self._in_frame = True", "                ok_frame = True\n                if self._in_frame and self._buf:\n                    frame = self._finalize_buffer()\n                    if frame is not None:\n                        frames.append(frame)\n                    else:\n                        ok_frame = False\n                self._buf.clear()\n                self._in_escape = False\n                self._in_frame = ok_frame"),
        ("crc_scope_wrong", f"        crc_data = {crc_data_expr}", f"        crc_data = {wrong_crc_data_expr}"),
        ("crc_endian_wrong", f'        recv_crc = int.from_bytes(raw[-2:], "{crc_endian}")', f'        recv_crc = int.from_bytes(raw[-2:], "{wrong_endian}")'),
    ]
    secondary_bank = [
        ("escape_omits_esc_byte", "        if b == SYNC_BYTE or b == ESC_BYTE:", "        if b == SYNC_BYTE:"),
        ("unescape_allows_dangling_esc", '    if esc:\n        raise ValueError("dangling escape byte")', '    if esc and not out:\n        raise ValueError("dangling escape byte")'),
    ]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    decoder_buggy = _apply_mutations(decoder_gold, prim_muts)
    escape_buggy = _apply_mutations(escape_gold, sec_muts) if sec_muts else escape_gold
    editable = [f"{pkg}/decoder.py"] if band != "B3" else [f"{pkg}/decoder.py", f"{pkg}/escape.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/constants.py": constants_py, f"{pkg}/escape.py": escape_buggy, f"{pkg}/decoder.py": decoder_buggy}
    gold_files = {f"{pkg}/decoder.py": decoder_gold} | ({f"{pkg}/escape.py": escape_gold} if band == "B3" else {})
    smoke_src = f'''import unittest
from {pkg}.constants import CRC_ENDIAN, CRC_SCOPE, ESC_BYTE, ESC_XOR, MAX_PAYLOAD, SYNC_BYTE, crc16
from {pkg}.decoder import StreamDecoder

def _enc(m: int, p: bytes) -> bytes:
    h = bytes([m, len(p)])
    chk = crc16((h + p) if CRC_SCOPE == "header_and_payload" else p).to_bytes(2, CRC_ENDIAN)
    st = bytearray()
    for b in h + p + chk:
        st.extend([ESC_BYTE, b ^ ESC_XOR] if b in (SYNC_BYTE, ESC_BYTE) else [b])
    return bytes([SYNC_BYTE]) + bytes(st) + bytes([SYNC_BYTE])

class SmokeWireFrame(unittest.TestCase):
    def test_split_escape_and_max(self):
        dec = StreamDecoder()
        wire = _enc(2, bytes([SYNC_BYTE, ESC_BYTE, 0x41]))
        i = wire.index(ESC_BYTE)
        got = dec.feed(wire[: i + 1]) + dec.feed(wire[i + 1 :])
        self.assertEqual([f.payload for f in got], [bytes([SYNC_BYTE, ESC_BYTE, 0x41])])
        mp = bytes(range(MAX_PAYLOAD))
        self.assertEqual(len(dec.feed(_enc(3, mp))), 1)

'''

    hidden_tests = f'''import unittest
from {pkg}.constants import (
    ALLOW_EMPTY_PAYLOAD,
    CRC_ENDIAN,
    CRC_SCOPE,
    ESC_BYTE,
    ESC_XOR,
    MAX_PAYLOAD,
    SYNC_BYTE,
)
from {pkg}.constants import crc16
from {pkg}.decoder import StreamDecoder
from {pkg}.escape import escape_bytes, unescape_bytes


def _stuff_ref(raw: bytes) -> bytes:
    out = bytearray()
    for b in raw:
        if b in (SYNC_BYTE, ESC_BYTE):
            out.extend([ESC_BYTE, b ^ ESC_XOR])
        else:
            out.append(b)
    return bytes(out)


def _mk_frame(mtype: int, payload: bytes) -> bytes:
    hdr = bytes([mtype, len(payload)])
    crc_in = (hdr + payload) if CRC_SCOPE == "header_and_payload" else payload
    chk = crc16(crc_in).to_bytes(2, CRC_ENDIAN)
    return bytes([SYNC_BYTE]) + _stuff_ref(hdr + payload + chk) + bytes([SYNC_BYTE])


class HiddenWireFrameTests(unittest.TestCase):
    def test_01_normal_frame(self):
        dec = StreamDecoder()
        out = dec.feed(_mk_frame(7, b"hello"))
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0].msg_type, out[0].payload), (7, b"hello"))

    def test_02_empty_payload_policy(self):
        dec = StreamDecoder()
        out = dec.feed(_mk_frame(0, b""))
        if ALLOW_EMPTY_PAYLOAD:
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0].payload, b"")
            self.assertEqual(dec.stats.length_errors, 0)
        else:
            self.assertEqual(out, [])
            self.assertEqual(dec.stats.length_errors, 1)

    def test_03_exact_max_payload_accepted(self):
        dec = StreamDecoder()
        p = bytes(range(MAX_PAYLOAD))
        out = dec.feed(_mk_frame(9, p))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].payload, p)

    def test_04_oversize_payload_rejected(self):
        dec = StreamDecoder()
        p = b"x" * (MAX_PAYLOAD + 1)
        hdr = bytes([3, len(p)])
        chk = crc16((hdr + p) if CRC_SCOPE == "header_and_payload" else p).to_bytes(2, CRC_ENDIAN)
        wire = bytes([SYNC_BYTE]) + _stuff_ref(hdr + p + chk) + bytes([SYNC_BYTE])
        self.assertEqual(dec.feed(wire), [])
        self.assertEqual(dec.stats.oversize_errors, 1)

    def test_05_byte_by_byte_escape_split(self):
        dec = StreamDecoder()
        payload = bytes([SYNC_BYTE, ESC_BYTE, SYNC_BYTE, ESC_BYTE, 1, 254])
        wire = _mk_frame(4, payload)
        got = []
        for i in range(len(wire)):
            got.extend(dec.feed(wire[i : i + 1]))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0].payload, payload)

    def test_06_escape_roundtrip_and_dangling_guard(self):
        raw = bytes([1, ESC_BYTE, SYNC_BYTE, ESC_BYTE ^ ESC_XOR, 99])
        self.assertEqual(unescape_bytes(escape_bytes(raw)), raw)
        with self.assertRaises(ValueError):
            unescape_bytes(bytes([1, 2, ESC_BYTE]))

    def test_07_shared_sync_resync_after_bad_crc(self):
        dec = StreamDecoder()
        hdr = bytes([1, 3])
        crc_in = (hdr + b"bad") if CRC_SCOPE == "header_and_payload" else b"bad"
        bad_chk = (crc16(crc_in) ^ 0x0001).to_bytes(2, CRC_ENDIAN)
        bad_body = _stuff_ref(hdr + b"bad" + bad_chk)
        good = _mk_frame(2, b"good")
        # Single shared SYNC between corrupt frame and valid frame
        out = dec.feed(bytes([SYNC_BYTE]) + bad_body + good)
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0].msg_type, out[0].payload), (2, b"good"))
        self.assertEqual(dec.stats.crc_errors, 1)

    def test_08_truncated_header_shared_sync_resync(self):
        dec = StreamDecoder()
        good = _mk_frame(5, b"ok!")
        out = dec.feed(bytes([SYNC_BYTE, 1, 2]) + good)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].payload, b"ok!")
        self.assertEqual(dec.stats.length_errors, 1)

    def test_09_leading_garbage_and_idle_sync(self):
        dec = StreamDecoder()
        good = _mk_frame(8, b"abc")
        out = dec.feed(bytes([1, 2, 3, SYNC_BYTE, SYNC_BYTE]) + good)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].payload, b"abc")
        self.assertEqual(dec.stats.length_errors, 0)

    def test_10_back_to_back_shared_sync(self):
        dec = StreamDecoder()
        f1 = _mk_frame(1, b"first")
        f2 = _mk_frame(2, b"second")
        out = dec.feed(f1 + f2[1:])
        self.assertEqual([(f.msg_type, f.payload) for f in out], [(1, b"first"), (2, b"second")])

    def test_11_wrong_crc_scope_rejected(self):
        dec = StreamDecoder()
        hdr = bytes([11, 4])
        wrong_in = b"data" if CRC_SCOPE == "header_and_payload" else (hdr + b"data")
        bad_chk = crc16(wrong_in).to_bytes(2, CRC_ENDIAN)
        bad_wire = bytes([SYNC_BYTE]) + _stuff_ref(hdr + b"data" + bad_chk) + bytes([SYNC_BYTE])
        self.assertEqual(dec.feed(bad_wire), [])
        self.assertEqual(dec.stats.crc_errors, 1)

    def test_12_wrong_crc_endian_rejected(self):
        dec = StreamDecoder()
        hdr = bytes([12, 4])
        crc_in = (hdr + b"test") if CRC_SCOPE == "header_and_payload" else b"test"
        other_end = "little" if CRC_ENDIAN == "big" else "big"
        val = crc16(crc_in)
        if (val >> 8) != (val & 0xFF):
            bad_chk = val.to_bytes(2, other_end)
            bad_wire = bytes([SYNC_BYTE]) + _stuff_ref(hdr + b"test" + bad_chk) + bytes([SYNC_BYTE])
            self.assertEqual(dec.feed(bad_wire), [])
            self.assertEqual(dec.stats.crc_errors, 1)
        self.assertEqual(len(dec.feed(_mk_frame(12, b"test"))), 1)
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    reasoning = (
        f"Checked `{pkg}/constants.py` and `smoke_test.py` (`CRC_SCOPE={crc_scope}`, `CRC_ENDIAN={crc_endian}`, "
        f"`ALLOW_EMPTY_PAYLOAD={allow_empty}`). Fixed {len(bug_names)} coupled defects ({', '.join(bug_names)}) "
        f"across `{', '.join(editable)}`. Emitting complete updated file(s)."
    )
    return {
        "family": "frame_codec",
        "band": band,
        "variant_sig": f"{pkg}:{crc_scope}:{crc_endian}:{allow_empty}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 12,
        "task_summary": (
            f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/constants.py`."
        ),
        "gold_reasoning": reasoning,
        "single_mut_checks": [(f"{pkg}/decoder.py", decoder_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/escape.py", escape_gold, [m]) for m in sec_muts]),
    }


# =============================================================================
# FAMILY 4: interval_cron (Half-Open Interval Merge, Blackout & Concurrency Planner)
# =============================================================================
def _build_interval_cron(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["slot_sched", "win_plan", "cal_alloc"])
    merge_touching, sort_policy = rng.choice([True, False]), rng.choice(["priority_desc_dur_asc", "priority_desc_deadline_asc"])
    global_cap, tenant_cap = rng.choice([2, 3]), 1
    sort_p = "higher priority, shorter duration, smaller job_id" if sort_policy == "priority_desc_dur_asc" else "higher priority, earlier latest, smaller job_id"
    touch_p = "merge touching `[0,10)+[10,20)->[0,20)`" if merge_touching else "merge ONLY strictly overlapping (keep touching separate)"

    time_types_py = f'''\"\"\"Interval planner contract for {pkg}.
1. Half-open `[start, end)`; touching intervals do NOT overlap.
2. `blackout.py`: sort & {touch_p}; union blackouts (incl. touching) before subtracting (keep left+right fragments).
3. `planner.py`: order by {sort_p}; place each valid job at earliest `s` with `[s,s+dur)` inside one window & `[earliest,latest]`, global<=GLOBAL_CONCURRENCY_CAP & tenant<=TENANT_CONCURRENCY_CAP across full span. Return sorted by (start,end,job_id).
\"\"\"
from __future__ import annotations
from dataclasses import dataclass

MERGE_TOUCHING, SORT_POLICY = {merge_touching!r}, "{sort_policy}"
GLOBAL_CONCURRENCY_CAP, TENANT_CONCURRENCY_CAP = {global_cap}, {tenant_cap}

class ScheduleError(Exception): pass

@dataclass(frozen=True)
class Interval:
    start: int
    end: int
    def __post_init__(self) -> None:
        if self.start >= self.end:
            raise ScheduleError(f"invalid [{{self.start}}, {{self.end}})")

@dataclass(frozen=True)
class JobReq:
    job_id: str
    tenant_id: str
    duration: int
    earliest: int
    latest: int
    priority: int = 0

@dataclass(frozen=True)
class ScheduledSlot:
    job_id: str
    tenant_id: str
    start: int
    end: int

def valid_request(job: JobReq) -> bool:
    return job.duration > 0 and job.earliest + job.duration <= job.latest
'''

    join_rule = "iv.start <= prev.end" if merge_touching else "(iv.start <= prev.end if union_touching else iv.start < prev.end)"
    wrong_join_rule = "(iv.start <= prev.end if union_touching else iv.start < prev.end)" if merge_touching else "iv.start <= prev.end"
    blackout_gold = f'''\"\"\"Interval union and blackout subtraction.\"\"\"
from __future__ import annotations
from {pkg}.time_types import Interval

def merge_intervals(intervals: list[Interval], *, union_touching: bool = False) -> list[Interval]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda iv: (iv.start, iv.end))
    merged = [ordered[0]]
    for iv in ordered[1:]:
        prev = merged[-1]
        can_join = {join_rule}
        if can_join:
            merged[-1] = Interval(prev.start, max(prev.end, iv.end))
        else:
            merged.append(iv)
    return merged

def subtract_blackouts(avail: list[Interval], blackouts: list[Interval]) -> list[Interval]:
    free = merge_intervals(avail)
    if not free or not blackouts:
        return free
    blocked = merge_intervals(blackouts, union_touching=True)
    result: list[Interval] = []
    for iv in free:
        pieces = [iv]
        for b in blocked:
            nxt: list[Interval] = []
            for p in pieces:
                if b.end <= p.start or b.start >= p.end:
                    nxt.append(p)
                else:
                    if p.start < b.start:
                        nxt.append(Interval(p.start, b.start))
                    if b.end < p.end:
                        nxt.append(Interval(b.end, p.end))
            pieces = nxt
        result.extend(pieces)
    return result
'''

    sort_key_expr = "(-j.priority, j.duration, j.job_id)" if sort_policy == "priority_desc_dur_asc" else "(-j.priority, j.latest, j.job_id)"
    planner_gold = f'''\"\"\"Multi-tenant priority interval scheduler.\"\"\"
from __future__ import annotations
from {pkg}.blackout import subtract_blackouts
from {pkg}.time_types import (
    GLOBAL_CONCURRENCY_CAP, TENANT_CONCURRENCY_CAP, Interval, JobReq, ScheduledSlot, valid_request,
)

def _peak_overlap(placed: list[ScheduledSlot], start: int, end: int, tenant_id: str | None = None) -> int:
    events: list[tuple[int, int]] = [(start, 1), (end, -1)]
    for sl in placed:
        if tenant_id is not None and sl.tenant_id != tenant_id:
            continue
        if sl.start < end and start < sl.end:
            events.append((max(start, sl.start), 1))
            events.append((min(end, sl.end), -1))
    events.sort(key=lambda pair: (pair[0], pair[1]))
    cur = peak = 0
    for _, d in events:
        cur += d
        if cur > peak:
            peak = cur
    return peak

def _fits_caps(placed: list[ScheduledSlot], tenant_id: str, start: int, end: int) -> bool:
    if _peak_overlap(placed, start, end) > GLOBAL_CONCURRENCY_CAP:
        return False
    if _peak_overlap(placed, start, end, tenant_id=tenant_id) > TENANT_CONCURRENCY_CAP:
        return False
    return True

def _earliest_slot(free_windows: list[Interval], placed: list[ScheduledSlot], job: JobReq) -> ScheduledSlot | None:
    if not valid_request(job):
        return None
    for win in free_windows:
        w0, w1 = max(win.start, job.earliest), min(win.end, job.latest)
        if w1 - w0 < job.duration:
            continue
        candidates = {{w0}}
        for sl in placed:
            if w0 < sl.end <= w1 - job.duration:
                candidates.add(sl.end)
        for s in sorted(candidates):
            e = s + job.duration
            if e <= w1 and _fits_caps(placed, job.tenant_id, s, e):
                return ScheduledSlot(job.job_id, job.tenant_id, s, e)
    return None

def plan_jobs(availability: list[Interval], blackouts: list[Interval], jobs: list[JobReq]) -> list[ScheduledSlot]:
    free_windows = subtract_blackouts(availability, blackouts)
    ordered = sorted(jobs, key=lambda j: {sort_key_expr})
    placed: list[ScheduledSlot] = []
    for job in ordered:
        slot = _earliest_slot(free_windows, placed, job)
        if slot is not None:
            placed.append(slot)
    placed.sort(key=lambda s: (s.start, s.end, s.job_id))
    return placed
'''

    primary_bank = [
        ("tenant_uses_global_cap", "    if _peak_overlap(placed, start, end, tenant_id=tenant_id) > TENANT_CONCURRENCY_CAP:", "    if _peak_overlap(placed, start, end, tenant_id=tenant_id) > max(GLOBAL_CONCURRENCY_CAP, TENANT_CONCURRENCY_CAP):"),
        ("candidates_use_slot_start_not_end", "        for sl in placed:\n            if w0 < sl.end <= w1 - job.duration:\n                candidates.add(sl.end)", "        for sl in placed:\n            if w0 < sl.start <= w1 - job.duration:\n                candidates.add(sl.start)"),
        ("start_point_only_concurrency", "    if _peak_overlap(placed, start, end) > GLOBAL_CONCURRENCY_CAP:", "    if _peak_overlap(placed, start, start + 1) > GLOBAL_CONCURRENCY_CAP:"),
        ("sweep_processes_start_before_end", "    events.sort(key=lambda pair: (pair[0], pair[1]))", "    events.sort(key=lambda pair: (pair[0], -pair[1]))"),
        ("sort_omits_secondary_tiebreak", f"    ordered = sorted(jobs, key=lambda j: {sort_key_expr})", "    ordered = sorted(jobs, key=lambda j: (-j.priority, j.job_id))"),
    ]
    secondary_bank = [
        ("blackout_drops_right_fragment", "                    if p.start < b.start:\n                        nxt.append(Interval(p.start, b.start))\n                    if b.end < p.end:\n                        nxt.append(Interval(b.end, p.end))", "                    if p.start < b.start:\n                        nxt.append(Interval(p.start, b.start))"),
        ("merge_touching_policy_inverted", f"        can_join = {join_rule}", f"        can_join = {wrong_join_rule}"),
    ]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    planner_buggy = _apply_mutations(planner_gold, prim_muts)
    blackout_buggy = _apply_mutations(blackout_gold, sec_muts) if sec_muts else blackout_gold
    editable = [f"{pkg}/planner.py"] if band != "B3" else [f"{pkg}/planner.py", f"{pkg}/blackout.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/time_types.py": time_types_py, f"{pkg}/blackout.py": blackout_buggy, f"{pkg}/planner.py": planner_buggy}
    gold_files = {f"{pkg}/planner.py": planner_gold} | ({f"{pkg}/blackout.py": blackout_gold} if band == "B3" else {})
    smoke_src = f'''import unittest
from {pkg}.planner import plan_jobs
from {pkg}.time_types import Interval, JobReq

class SmokePlanner(unittest.TestCase):
    def test_same_tenant_serializes(self):
        jobs = [JobReq("j1", "acme", 10, 0, 30, 5), JobReq("j2", "acme", 10, 0, 30, 5)]
        slots = plan_jobs([Interval(0, 30)], [], jobs)
        self.assertEqual([(s.job_id, s.start, s.end) for s in slots], [("j1", 0, 10), ("j2", 10, 20)])

'''

    hidden_tests = f'''import unittest
from {pkg}.blackout import merge_intervals, subtract_blackouts
from {pkg}.planner import plan_jobs
from {pkg}.time_types import (
    GLOBAL_CONCURRENCY_CAP,
    MERGE_TOUCHING,
    SORT_POLICY,
    Interval,
    JobReq,
    ScheduleError,
)


class HiddenCronPlanTests(unittest.TestCase):
    def test_01_invalid_interval_raises(self):
        with self.assertRaises(ScheduleError):
            Interval(10, 10)

    def test_02_merge_respects_touching_policy(self):
        res = merge_intervals([Interval(10, 20), Interval(0, 10)])
        if MERGE_TOUCHING:
            self.assertEqual(res, [Interval(0, 20)])
        else:
            self.assertEqual(res, [Interval(0, 10), Interval(10, 20)])

    def test_03_blackout_splits_into_both_fragments(self):
        res = subtract_blackouts([Interval(0, 50)], [Interval(15, 25)])
        self.assertEqual(res, [Interval(0, 15), Interval(25, 50)])

    def test_04_unsorted_overlapping_blackouts(self):
        res = subtract_blackouts([Interval(0, 60)], [Interval(30, 45), Interval(10, 25), Interval(20, 35)])
        self.assertEqual(res, [Interval(0, 10), Interval(45, 60)])

    def test_05_same_tenant_serializes(self):
        jobs = [
            JobReq("a", "t1", 10, 0, 30, priority=10),
            JobReq("b", "t1", 10, 0, 30, priority=5),
        ]
        slots = plan_jobs([Interval(0, 30)], [], jobs)
        self.assertEqual([(s.job_id, s.start, s.end) for s in slots], [("a", 0, 10), ("b", 10, 20)])

    def test_06_multi_tenant_shares_global_cap(self):
        jobs = [JobReq(f"j{{i}}", f"t{{i}}", 10, 0, 30, priority=10 - i) for i in range(GLOBAL_CONCURRENCY_CAP + 1)]
        slots = plan_jobs([Interval(0, 30)], [], jobs)
        starts = sorted(s.start for s in slots)
        self.assertEqual(starts[:GLOBAL_CONCURRENCY_CAP], [0] * GLOBAL_CONCURRENCY_CAP)
        self.assertEqual(starts[-1], 10)

    def test_07_mid_interval_concurrency_spike_blocked(self):
        jobs = [
            JobReq(f"hi{{i}}", f"t{{i}}", 10, 10, 20, priority=100) for i in range(GLOBAL_CONCURRENCY_CAP)
        ] + [
            JobReq("long", "tx", 15, 0, 40, priority=1),
        ]
        slots = plan_jobs([Interval(0, 40)], [], jobs)
        long_slot = next(s for s in slots if s.job_id == "long")
        self.assertEqual((long_slot.start, long_slot.end), (20, 35))

    def test_08_secondary_sort_tiebreak(self):
        jobs = [
            JobReq("a_slow_late", "t1", 8, 0, 10, priority=5),
            JobReq("b_fast_early", "t1", 5, 0, 8, priority=5),
        ]
        slots = plan_jobs([Interval(0, 10)], [], jobs)
        self.assertEqual([s.job_id for s in slots], ["b_fast_early"])

        jobs2 = [
            JobReq("a_short_late", "t1", 4, 0, 10, priority=5),
            JobReq("b_long_early", "t1", 6, 0, 7, priority=5),
        ]
        slots2 = plan_jobs([Interval(0, 7)], [], jobs2)
        if SORT_POLICY == "priority_desc_dur_asc":
            self.assertEqual([s.job_id for s in slots2], ["a_short_late"])
        else:
            self.assertEqual([s.job_id for s in slots2], ["b_long_early"])

    def test_09_place_into_right_post_blackout_fragment(self):
        slots = plan_jobs([Interval(0, 50)], [Interval(5, 20)], [JobReq("need20", "t1", 20, 0, 50, 5)])
        self.assertEqual([(s.job_id, s.start, s.end) for s in slots], [("need20", 20, 40)])

    def test_10_touching_slots_zero_conflict(self):
        jobs = [
            JobReq("j1", "t1", 5, 0, 5, priority=5),
            JobReq("j2", "t1", 5, 5, 10, priority=5),
            JobReq("j3", "t1", 5, 10, 15, priority=5),
        ]
        slots = plan_jobs([Interval(0, 15)], [], jobs)
        self.assertEqual([(s.job_id, s.start, s.end) for s in slots], [("j1", 0, 5), ("j2", 5, 10), ("j3", 10, 15)])

    def test_11_spanning_touching_availability_follows_policy(self):
        slots = plan_jobs([Interval(0, 10), Interval(10, 20)], [], [JobReq("span", "t1", 15, 0, 20, 5)])
        if MERGE_TOUCHING:
            self.assertEqual([(s.start, s.end) for s in slots], [(0, 15)])
        else:
            self.assertEqual(slots, [])

    def test_12_three_back_to_back_same_tenant(self):
        jobs = [
            JobReq("j1", "t1", 6, 0, 20, priority=10),
            JobReq("j2", "t1", 6, 0, 20, priority=9),
            JobReq("j3", "t1", 6, 0, 20, priority=8),
        ]
        slots = plan_jobs([Interval(0, 20)], [], jobs)
        self.assertEqual([(s.job_id, s.start, s.end) for s in slots], [("j1", 0, 6), ("j2", 6, 12), ("j3", 12, 18)])

    def test_13_adjacent_existing_slots_mid_span_no_false_spike(self):
        jobs = (
            [JobReq(f"early{{i}}", f"te{{i}}", 10, 0, 10, priority=100) for i in range(GLOBAL_CONCURRENCY_CAP - 1)]
            + [JobReq(f"late{{i}}", f"tl{{i}}", 10, 10, 20, priority=100) for i in range(GLOBAL_CONCURRENCY_CAP - 1)]
            + [JobReq("bridge", "tb", 10, 5, 15, priority=1)]
        )
        slots = plan_jobs([Interval(0, 20)], [], jobs)
        bridge = [s for s in slots if s.job_id == "bridge"]
        self.assertEqual([(s.start, s.end) for s in bridge], [(5, 15)])
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    reasoning = (
        f"Checked `{pkg}/time_types.py` and `smoke_test.py` (`MERGE_TOUCHING={merge_touching}`, `SORT_POLICY={sort_policy}`). "
        f"Fixed {len(bug_names)} coupled defects ({', '.join(bug_names)}) across `{', '.join(editable)}`. Emitting complete updated file(s)."
    )
    return {
        "family": "interval_cron",
        "band": band,
        "variant_sig": f"{pkg}:{merge_touching}:{sort_policy}:{global_cap}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 13,
        "task_summary": (
            f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/time_types.py`."
        ),
        "gold_reasoning": reasoning,
        "single_mut_checks": [(f"{pkg}/planner.py", planner_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/blackout.py", blackout_gold, [m]) for m in sec_muts]),
    }


# =============================================================================
# FAMILY 5: range_index (Multi-Segment LSM Range Index, Tombstones & Tags)
# =============================================================================
def _build_range_index(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["lsm_store", "seg_index", "kv_range"])
    tie_rule, tag_mode, wm_rule = rng.choice(["tombstone_wins", "value_wins"]), rng.choice(["any_tag", "all_tags"]), rng.choice(["strict_lt", "inclusive_le"])
    tie_p = "tombstone beats live" if tie_rule == "tombstone_wins" else "live beats tombstone"
    tag_p = "ANY requested tag" if tag_mode == "any_tag" else "ALL requested tags"
    wm_p = "`ts < gc_watermark`" if wm_rule == "strict_lt" else "`ts <= gc_watermark`"

    comparator_py = f'''\"\"\"LSM range-index contract for {pkg}.
1. Winner: higher `ts` wins; tie `(key,ts)`: {tie_p}; winning tombstone deletes key.
2. `range_scan`: honor min/max_inclusive & `key > after_key`; `next_cursor` = last key ONLY if more matching live keys exist beyond `limit`.
3. `query_by_tags`: live winners matching {tag_p}. `compact`: 1 sorted segment; drop tombstones with {wm_p}.
\"\"\"
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

EQUAL_TS_PRECEDENCE, TAG_MATCH_MODE, COMPACTION_WATERMARK_RULE = "{tie_rule}", "{tag_mode}", "{wm_rule}"

@dataclass(frozen=True)
class Record:
    key: str
    value: object
    ts: int
    tags: tuple[str, ...] = ()
    is_tombstone: bool = False

@dataclass(frozen=True)
class PageResult:
    items: list[tuple[str, object]]
    next_cursor: str | None

@dataclass
class Segment:
    seg_id: int
    level: int
    records: list[Record]

@dataclass
class IndexStats:
    flushes: int = 0
    compactions: int = 0
    scans: int = 0

def normalize_tags(tags: Iterable[str] | None) -> tuple[str, ...]:
    return tuple(sorted({{str(t).strip() for t in tags if str(t).strip()}})) if tags else ()
'''

    tie_expr = "(1 if rec.is_tombstone else 0)" if tie_rule == "tombstone_wins" else "(0 if rec.is_tombstone else 1)"
    wm_cond = "rec.ts < gc_watermark" if wm_rule == "strict_lt" else "rec.ts <= gc_watermark"
    wrong_wm_cond = "rec.ts <= gc_watermark" if wm_rule == "strict_lt" else "rec.ts < gc_watermark"
    segment_gold = f'''\"\"\"Segment merge and tombstone compaction.\"\"\"
from __future__ import annotations
from {pkg}.comparator import Record, Segment

def _rank(rec: Record) -> tuple[int, int]:
    return (rec.ts, {tie_expr})

def merge_winning_records(segments: list[Segment], memtable: list[Record]) -> list[Record]:
    best: dict[str, Record] = {{}}
    for rec in [r for s in segments for r in s.records] + list(memtable):
        prev = best.get(rec.key)
        if prev is None or _rank(rec) > _rank(prev):
            best[rec.key] = rec
    return [best[k] for k in sorted(best)]

def compact_records(records: list[Record], gc_watermark: int) -> list[Record]:
    return [rec for rec in records if not (rec.is_tombstone and {wm_cond})]
'''

    tag_pred = "any(t in r.tags for t in want)" if tag_mode == "any_tag" else "all(t in r.tags for t in want)"
    wrong_tag_pred = "all(t in r.tags for t in want)" if tag_mode == "any_tag" else "any(t in r.tags for t in want)"
    engine_gold = f'''\"\"\"Multi-segment LSM range index with cursor pagination and tag search.\"\"\"
from __future__ import annotations
from typing import Iterable
from {pkg}.comparator import IndexStats, PageResult, Record, Segment, normalize_tags
from {pkg}.segment import compact_records, merge_winning_records

class RangeIndex:
    def __init__(self) -> None:
        self._memtable: list[Record] = []
        self._segments: list[Segment] = []
        self._next_seg_id = 1
        self.stats = IndexStats()

    def put(self, key: str, value: object, ts: int, tags: Iterable[str] | None = None) -> None:
        self._memtable.append(Record(key, value, ts, normalize_tags(tags), False))

    def delete(self, key: str, ts: int) -> None:
        self._memtable.append(Record(key, None, ts, (), True))

    def flush(self) -> int:
        if not self._memtable:
            return 0
        seg = Segment(self._next_seg_id, 0, merge_winning_records([], self._memtable))
        self._next_seg_id += 1
        self._segments.append(seg)
        self._memtable.clear()
        self.stats.flushes += 1
        return seg.seg_id

    def _resolved_live(self) -> list[Record]:
        winners = merge_winning_records(self._segments, self._memtable)
        return [r for r in winners if not r.is_tombstone]

    def get(self, key: str) -> object | None:
        return next((r.value for r in self._resolved_live() if r.key == key), None)

    def _in_bounds(self, key: str, min_key: str | None, max_key: str | None, min_inclusive: bool, max_inclusive: bool, after_key: str | None) -> bool:
        if after_key is not None and key <= after_key:
            return False
        if min_key is not None and (key < min_key if min_inclusive else key <= min_key):
            return False
        if max_key is not None and (key > max_key if max_inclusive else key >= max_key):
            return False
        return True

    def range_scan(self, min_key: str | None = None, max_key: str | None = None, *, min_inclusive: bool = True, max_inclusive: bool = True, limit: int | None = None, after_key: str | None = None) -> PageResult:
        self.stats.scans += 1
        matched = [(r.key, r.value) for r in self._resolved_live() if self._in_bounds(r.key, min_key, max_key, min_inclusive, max_inclusive, after_key)]
        if limit is None:
            return PageResult(matched, None)
        page = matched[:limit]
        next_cur = page[-1][0] if len(matched) > limit else None
        return PageResult(page, next_cur)

    def query_by_tags(self, tags: Iterable[str]) -> list[str]:
        want = normalize_tags(tags)
        if not want:
            return []
        return [r.key for r in self._resolved_live() if {tag_pred}]

    def compact(self, gc_watermark: int) -> int:
        comp = compact_records(merge_winning_records(self._segments, self._memtable), gc_watermark)
        self._memtable.clear()
        self._segments = [Segment(self._next_seg_id, 1, comp)] if comp else []
        self._next_seg_id += 1
        self.stats.compactions += 1
        return len(comp)
'''

    primary_bank = [
        ("tombstone_resurrection", "    def _resolved_live(self) -> list[Record]:\n        winners = merge_winning_records(self._segments, self._memtable)\n        return [r for r in winners if not r.is_tombstone]", "    def _resolved_live(self) -> list[Record]:\n        live_only = [r for s in self._segments for r in s.records if not r.is_tombstone] + [r for r in self._memtable if not r.is_tombstone]\n        return merge_winning_records([], live_only)"),
        ("exclusive_min_bound_ignored", "if min_key is not None and (key < min_key if min_inclusive else key <= min_key):", "if min_key is not None and key < min_key:"),
        ("cursor_exact_page_end", "        next_cur = page[-1][0] if len(matched) > limit else None", "        next_cur = page[-1][0] if len(page) == limit and page else None"),
        ("tag_match_mode_wrong", f"        return [r.key for r in self._resolved_live() if {tag_pred}]", f"        return [r.key for r in self._resolved_live() if {wrong_tag_pred}]"),
        ("after_key_inclusive_duplicate", "        if after_key is not None and key <= after_key:", "        if after_key is not None and key < after_key:"),
    ]
    secondary_bank = [
        ("segment_ignores_equal_ts_tie", "        if prev is None or _rank(rec) > _rank(prev):", "        if prev is None or _rank(rec)[0] > _rank(prev)[0]:"),
        ("compaction_watermark_off_by_one", f"not (rec.is_tombstone and {wm_cond})", f"not (rec.is_tombstone and {wrong_wm_cond})"),
    ]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    engine_buggy = _apply_mutations(engine_gold, prim_muts)
    segment_buggy = _apply_mutations(segment_gold, sec_muts) if sec_muts else segment_gold
    editable = [f"{pkg}/index_engine.py"] if band != "B3" else [f"{pkg}/index_engine.py", f"{pkg}/segment.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/comparator.py": comparator_py, f"{pkg}/segment.py": segment_buggy, f"{pkg}/index_engine.py": engine_buggy}
    gold_files = {f"{pkg}/index_engine.py": engine_gold} | ({f"{pkg}/segment.py": segment_gold} if band == "B3" else {})
    smoke_src = f'''import unittest
from {pkg}.index_engine import RangeIndex

class SmokeRangeIndex(unittest.TestCase):
    def test_delete_and_exclusive_min(self):
        idx = RangeIndex()
        for k, v in (("a", 1), ("b", 2), ("c", 3)):
            idx.put(k, v, ts=1)
        idx.flush()
        idx.delete("b", ts=5)
        self.assertIsNone(idx.get("b"))
        self.assertEqual(idx.range_scan("a", "c", min_inclusive=False, max_inclusive=True).items, [("c", 3)])

'''

    hidden_tests = f'''import unittest
from {pkg}.comparator import COMPACTION_WATERMARK_RULE, EQUAL_TS_PRECEDENCE, TAG_MATCH_MODE
from {pkg}.index_engine import RangeIndex


class HiddenRangeIndexTests(unittest.TestCase):
    def test_01_tombstone_prevents_resurrection(self):
        idx = RangeIndex()
        idx.put("k1", "old", ts=10)
        idx.flush()
        idx.delete("k1", ts=20)
        idx.flush()
        self.assertIsNone(idx.get("k1"))
        self.assertEqual(idx.range_scan().items, [])

    def test_02_reinsert_after_delete(self):
        idx = RangeIndex()
        idx.put("k1", "v1", ts=1)
        idx.delete("k1", ts=2)
        idx.flush()
        idx.put("k1", "v3", ts=3)
        self.assertEqual(idx.get("k1"), "v3")

    def test_03_exclusive_bounds(self):
        idx = RangeIndex()
        for k in ("a", "b", "c", "d"):
            idx.put(k, k.upper(), ts=1)
        p = idx.range_scan("a", "d", min_inclusive=False, max_inclusive=False)
        self.assertEqual(p.items, [("b", "B"), ("c", "C")])

    def test_04_pagination_exact_end_and_cursor_advance(self):
        idx = RangeIndex()
        for k in ("a", "b", "c", "d"):
            idx.put(k, 1, ts=1)
        p1 = idx.range_scan(limit=2)
        self.assertEqual(p1.items, [("a", 1), ("b", 1)])
        self.assertEqual(p1.next_cursor, "b")
        p2 = idx.range_scan(limit=2, after_key=p1.next_cursor)
        self.assertEqual(p2.items, [("c", 1), ("d", 1)])
        self.assertIsNone(p2.next_cursor)

    def test_05_pagination_across_tombstones(self):
        idx = RangeIndex()
        for k in ("a", "b", "c", "d"):
            idx.put(k, k, ts=1)
        idx.flush()
        idx.delete("b", ts=5)
        p1 = idx.range_scan(limit=2)
        self.assertEqual(p1.items, [("a", "a"), ("c", "c")])
        self.assertEqual(p1.next_cursor, "c")
        p2 = idx.range_scan(limit=2, after_key=p1.next_cursor)
        self.assertEqual(p2.items, [("d", "d")])
        self.assertIsNone(p2.next_cursor)

    def test_06_secondary_tag_match_mode(self):
        idx = RangeIndex()
        idx.put("u1", 1, ts=1, tags=["red", "vip"])
        idx.put("u2", 2, ts=1, tags=["red"])
        idx.put("u3", 3, ts=1, tags=["blue"])
        res = idx.query_by_tags(["red", "vip"])
        if TAG_MATCH_MODE == "any_tag":
            self.assertEqual(res, ["u1", "u2"])
        else:
            self.assertEqual(res, ["u1"])

    def test_07_secondary_tag_update_and_delete(self):
        idx = RangeIndex()
        idx.put("u1", 1, ts=1, tags=["old"])
        idx.flush()
        idx.put("u1", 2, ts=2, tags=["new"])
        self.assertEqual(idx.query_by_tags(["old"]), [])
        idx.delete("u1", ts=3)
        self.assertEqual(idx.query_by_tags(["new"]), [])

    def test_08_equal_timestamp_both_orders(self):
        idx = RangeIndex()
        idx.put("t1", "live", ts=10)
        idx.flush()
        idx.delete("t1", ts=10)
        idx.delete("t2", ts=10)
        idx.flush()
        idx.put("t2", "live2", ts=10)
        if EQUAL_TS_PRECEDENCE == "tombstone_wins":
            self.assertIsNone(idx.get("t1"))
            self.assertIsNone(idx.get("t2"))
        else:
            self.assertEqual(idx.get("t1"), "live")
            self.assertEqual(idx.get("t2"), "live2")

    def test_09_compaction_watermark_boundary(self):
        idx = RangeIndex()
        idx.put("lt_del", 1, ts=2)
        idx.delete("lt_del", ts=5)
        idx.put("eq_del", 1, ts=2)
        idx.delete("eq_del", ts=10)
        idx.put("gt_del", 1, ts=2)
        idx.delete("gt_del", ts=12)
        idx.flush()
        idx.compact(gc_watermark=10)
        keys = [r.key for r in idx._segments[0].records]
        self.assertNotIn("lt_del", keys)
        self.assertIn("gt_del", keys)
        if COMPACTION_WATERMARK_RULE == "strict_lt":
            self.assertIn("eq_del", keys)
        else:
            self.assertNotIn("eq_del", keys)

    def test_10_stale_write_does_not_overwrite(self):
        idx = RangeIndex()
        idx.put("k", "new", ts=20)
        idx.flush()
        idx.put("k", "stale", ts=10)
        self.assertEqual(idx.get("k"), "new")

    def test_11_compaction_sorts_live_records(self):
        idx = RangeIndex()
        idx.put("z", 1, ts=1)
        idx.put("a", 2, ts=1)
        idx.flush()
        idx.put("a", 99, ts=5)
        idx.compact(gc_watermark=10)
        self.assertEqual(idx.range_scan().items, [("a", 99), ("z", 1)])

    def test_12_empty_flush_noop(self):
        idx = RangeIndex()
        self.assertEqual(idx.flush(), 0)
        self.assertEqual(idx.stats.flushes, 0)
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    reasoning = (
        f"Checked `{pkg}/comparator.py` and `smoke_test.py` (`EQUAL_TS_PRECEDENCE={tie_rule}`, `TAG_MATCH_MODE={tag_mode}`, "
        f"`COMPACTION_WATERMARK_RULE={wm_rule}`). Fixed {len(bug_names)} coupled defects ({', '.join(bug_names)}) "
        f"across `{', '.join(editable)}`. Emitting complete updated file(s)."
    )
    return {
        "family": "range_index",
        "band": band,
        "variant_sig": f"{pkg}:{tie_rule}:{tag_mode}:{wm_rule}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 12,
        "task_summary": (
            f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/comparator.py`."
        ),
        "gold_reasoning": reasoning,
        "single_mut_checks": [(f"{pkg}/index_engine.py", engine_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/segment.py", segment_gold, [m]) for m in sec_muts]),
    }


# =============================================================================
# FAMILY 6: rate_circuit (Hierarchical Token Bucket + Half-Open Circuit Breaker)
# =============================================================================
def _build_rate_circuit(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["traffic_ctrl", "quota_guard", "breaker_lim"])
    ho_max_probes, ho_successes_close, ho_fail_limit = rng.choice([1, 2]), rng.choice([2, 3]), rng.choice([1, 2])
    win_bound, cooldown_s, window_s, min_samples = rng.choice(["half_open_gt", "closed_ge"]), rng.choice([10.0, 15.0, 20.0]), rng.choice([30.0, 60.0]), rng.choice([4, 5])
    win_p = "`(now - window_sec, now]` (evict `<= cutoff`)" if win_bound == "half_open_gt" else "`[now - window_sec, now]` (evict `< cutoff`)"

    policies_py = f'''\"\"\"Rate+breaker ({pkg}): 1.Clamp dt<0; check breaker first (OPEN denies,0 deduct); check BOTH waits before deduct ("tenant_rate_limited" if tw>=gw else "global_rate_limited",retry_after=max).
2.CLOSED->OPEN at total>=MIN_SAMPLES&fail_rate>=FAIL_RATE_THRESHOLD; OPEN->HALF_OPEN at now>=opened+COOLDOWN_SEC; HALF_OPEN cap HALF_OPEN_MAX_PROBES ("half_open_probe_limit",0 deduct), HALF_OPEN_FAILURES_TO_REOPEN->OPEN, HALF_OPEN_SUCCESSES_TO_CLOSE->CLOSED+window.clear().
3.SlidingWindow: retain {win_p}.
\"\"\"
HALF_OPEN_MAX_PROBES, HALF_OPEN_SUCCESSES_TO_CLOSE, HALF_OPEN_FAILURES_TO_REOPEN = {ho_max_probes}, {ho_successes_close}, {ho_fail_limit}
WINDOW_BOUNDARY, COOLDOWN_SEC, WINDOW_SEC, MIN_SAMPLES, FAIL_RATE_THRESHOLD = "{win_bound}", {cooldown_s!r}, {window_s!r}, {min_samples}, 0.5

class BucketPolicy:
    def __init__(self, burst, refill_per_sec):
        self.burst, self.refill_per_sec = burst, refill_per_sec

class Decision:
    def __init__(self, allowed, reason, retry_after, breaker_state):
        self.allowed, self.reason, self.retry_after, self.breaker_state = allowed, reason, retry_after, breaker_state

class TransitionLog:
    def __init__(self):
        self.transitions = []

def wait_sec(avail, cost, rate):
    d = cost - avail
    return 0.0 if d <= 0 else (float("inf") if rate <= 0 else round(d / rate, 6))
'''

    evict_cmp = "<=" if win_bound == "half_open_gt" else "<"
    wrong_evict_cmp = "<" if win_bound == "half_open_gt" else "<="
    sliding_window_gold = f'''\"\"\"Time-bounded outcome sliding window.\"\"\"
from __future__ import annotations
from collections import deque

class SlidingWindow:
    def __init__(self, win: float) -> None:
        self._win, self._events = win, deque()
    def _evict(self, now: float) -> None:
        cutoff = now - self._win
        while self._events and self._events[0][0] {evict_cmp} cutoff:
            self._events.popleft()
    def add(self, now: float, ok: bool) -> None:
        self._evict(now)
        self._events.append((now, ok))
    def total(self, now: float) -> int:
        self._evict(now)
        return len(self._events)
    def failure_rate(self, now: float) -> float:
        tot = self.total(now)
        return 0.0 if tot == 0 else sum(1 for _, ok in self._events if not ok) / tot
    def clear(self) -> None:
        self._events.clear()
'''

    controller_gold = f'''\"\"\"Two-tier token-bucket rate limiter and 3-state circuit breaker.\"\"\"
from __future__ import annotations
from {pkg} import policies as P
from {pkg}.sliding_window import SlidingWindow

class _Bucket:
    def __init__(self, policy, ts):
        self.policy, self.tokens, self.last_ts = policy, policy.burst, ts
    def refill(self, now):
        dt = now - self.last_ts
        if dt > 0.0:
            self.tokens = min(self.policy.burst, self.tokens + dt * self.policy.refill_per_sec)
            self.last_ts = now
    def wait(self, cost):
        return P.wait_sec(self.tokens, cost, self.policy.refill_per_sec)

class RateCircuitController:
    def __init__(self, global_policy, tenant_policies, start_ts=0.0):
        self._glob = _Bucket(global_policy, start_ts)
        self._tens = {{t: _Bucket(p, start_ts) for t, p in tenant_policies.items()}}
        self.state, self._open_ts = "CLOSED", 0.0
        self._probes = self._ok = self._fails = 0
        self.window, self.log = SlidingWindow(P.WINDOW_SEC), P.TransitionLog()

    def _set(self, st, now):
        if self.state != st:
            self.log.transitions.append((now, self.state, st))
        self.state = st

    def _open(self, now):
        self._open_ts, self._ok, self._fails = now, 0, 0
        self._set("OPEN", now)

    def _advance(self, now):
        if self.state == "OPEN" and now >= self._open_ts + P.COOLDOWN_SEC:
            self._set("HALF_OPEN", now)
            self._probes = self._ok = self._fails = 0

    def allow(self, tid, cost, now):
        if tid not in self._tens:
            raise KeyError(tid)
        self._advance(now)
        st = self.state
        if st == "OPEN":
            return P.Decision(False, "circuit_open", round(max(0.0, self._open_ts + P.COOLDOWN_SEC - now), 6), st)
        if st == "HALF_OPEN" and self._probes >= P.HALF_OPEN_MAX_PROBES:
            return P.Decision(False, "half_open_probe_limit", 0.0, st)
        tb = self._tens[tid]
        tb.refill(now)
        self._glob.refill(now)
        tw, gw = tb.wait(cost), self._glob.wait(cost)
        if tw > 0.0 or gw > 0.0:
            return P.Decision(False, "tenant_rate_limited" if tw >= gw else "global_rate_limited", max(tw, gw), st)
        tb.tokens -= cost
        self._glob.tokens -= cost
        if st == "HALF_OPEN":
            self._probes += 1
        return P.Decision(True, "ok", 0.0, st)

    def record_outcome(self, ok, now):
        self._advance(now)
        if self.state == "HALF_OPEN":
            self._probes = max(0, self._probes - 1)
            if not ok:
                self._fails += 1
                if self._fails >= P.HALF_OPEN_FAILURES_TO_REOPEN:
                    self._open(now)
            else:
                self._ok += 1
                if self._ok >= P.HALF_OPEN_SUCCESSES_TO_CLOSE:
                    self.window.clear()
                    self._ok = self._fails = 0
                    self._set("CLOSED", now)
        elif self.state == "CLOSED":
            self.window.add(now, ok)
            if self.window.total(now) >= P.MIN_SAMPLES and self.window.failure_rate(now) >= P.FAIL_RATE_THRESHOLD:
                self._open(now)
        return self.state

    def tenant_tokens(self, tid):
        return round(self._tens[tid].tokens, 6)
'''

    primary_bank = [
        ("global_deny_token_leak", '        tw, gw = tb.wait(cost), self._glob.wait(cost)\n        if tw > 0.0 or gw > 0.0:\n            return P.Decision(False, "tenant_rate_limited" if tw >= gw else "global_rate_limited", max(tw, gw), st)\n        tb.tokens -= cost\n        self._glob.tokens -= cost', '        tw = tb.wait(cost)\n        if tw > 0.0:\n            return P.Decision(False, "tenant_rate_limited", tw, st)\n        tb.tokens -= cost\n        gw = self._glob.wait(cost)\n        if gw > 0.0:\n            return P.Decision(False, "global_rate_limited", gw, st)\n        self._glob.tokens -= cost'),
        ("half_open_probe_off_by_one", '        if st == "HALF_OPEN" and self._probes >= P.HALF_OPEN_MAX_PROBES:', '        if st == "HALF_OPEN" and self._probes > P.HALF_OPEN_MAX_PROBES:'),
        ("stale_window_on_recovery", '                if self._ok >= P.HALF_OPEN_SUCCESSES_TO_CLOSE:\n                    self.window.clear()', '                if self._ok >= P.HALF_OPEN_SUCCESSES_TO_CLOSE:'),
        ("clock_rewind_drains_tokens", "        dt = now - self.last_ts\n        if dt > 0.0:\n            self.tokens = min(self.policy.burst, self.tokens + dt * self.policy.refill_per_sec)\n            self.last_ts = now", "        dt = now - self.last_ts\n        self.tokens = min(self.policy.burst, self.tokens + dt * self.policy.refill_per_sec)\n        self.last_ts = now"),
        ("half_open_fail_off_by_one", "                if self._fails >= P.HALF_OPEN_FAILURES_TO_REOPEN:", "                if self._fails > P.HALF_OPEN_FAILURES_TO_REOPEN:"),
    ]
    secondary_bank = [("window_boundary_flipped", f"        while self._events and self._events[0][0] {evict_cmp} cutoff:", f"        while self._events and self._events[0][0] {wrong_evict_cmp} cutoff:")]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    controller_buggy = _apply_mutations(controller_gold, prim_muts)
    window_buggy = _apply_mutations(sliding_window_gold, sec_muts) if sec_muts else sliding_window_gold
    editable = [f"{pkg}/controller.py"] if band != "B3" else [f"{pkg}/controller.py", f"{pkg}/sliding_window.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/policies.py": policies_py, f"{pkg}/sliding_window.py": window_buggy, f"{pkg}/controller.py": controller_buggy}
    gold_files = {f"{pkg}/controller.py": controller_gold} | ({f"{pkg}/sliding_window.py": sliding_window_gold} if band == "B3" else {})
    smoke_src = f'''import unittest
from {pkg}.controller import RateCircuitController
from {pkg}.policies import COOLDOWN_SEC, HALF_OPEN_MAX_PROBES, MIN_SAMPLES, BucketPolicy as BP
class SmokeGuard(unittest.TestCase):
    def test_smoke(self):
        c = RateCircuitController(BP(5.0, 1.0), {{"a": BP(10.0, 1.0)}}, 0.0)
        self.assertFalse(c.allow("a", 8.0, 0.0).allowed)
        self.assertEqual(c.tenant_tokens("a"), 10.0)
        for _ in range(MIN_SAMPLES): c.record_outcome(False, 0.0)
        t = COOLDOWN_SEC + 1.0
        for _ in range(HALF_OPEN_MAX_PROBES): self.assertTrue(c.allow("a", 1.0, t).allowed)
        self.assertFalse(c.allow("a", 1.0, t).allowed)
'''

    hidden_tests = f'''import unittest
from {pkg}.controller import RateCircuitController
from {pkg}.policies import (
    COOLDOWN_SEC,
    HALF_OPEN_FAILURES_TO_REOPEN,
    HALF_OPEN_MAX_PROBES,
    HALF_OPEN_SUCCESSES_TO_CLOSE,
    MIN_SAMPLES,
    WINDOW_BOUNDARY,
    WINDOW_SEC,
    BucketPolicy,
)
from {pkg}.sliding_window import SlidingWindow


class HiddenGuardrailTests(unittest.TestCase):
    def _mk(self):
        return RateCircuitController(
            global_policy=BucketPolicy(burst=10.0, refill_per_sec=2.0),
            tenant_policies={{
                "t1": BucketPolicy(burst=10.0, refill_per_sec=2.0),
                "t2": BucketPolicy(burst=10.0, refill_per_sec=2.0),
            }},
            start_ts=0.0,
        )

    def test_01_basic_allow_and_refill(self):
        c = self._mk()
        self.assertTrue(c.allow("t1", 6.0, 0.0).allowed)
        self.assertEqual(c.tenant_tokens("t1"), 4.0)
        self.assertTrue(c.allow("t1", 6.0, 1.0).allowed)
        self.assertEqual(c.tenant_tokens("t1"), 0.0)

    def test_02_global_deny_preserves_tenant_tokens(self):
        c = self._mk()
        self.assertTrue(c.allow("t1", 8.0, 0.0).allowed)
        d = c.allow("t2", 5.0, 0.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.reason, "global_rate_limited")
        self.assertEqual(c.tenant_tokens("t2"), 10.0)
        self.assertAlmostEqual(d.retry_after, 1.5, places=5)

    def test_03_retry_after_max_of_both_buckets(self):
        c = RateCircuitController(
            global_policy=BucketPolicy(burst=1.0, refill_per_sec=1.0),
            tenant_policies={{"t1": BucketPolicy(burst=1.0, refill_per_sec=0.5)}},
            start_ts=0.0,
        )
        d = c.allow("t1", 3.0, 0.0)
        self.assertFalse(d.allowed)
        self.assertAlmostEqual(d.retry_after, 4.0, places=5)
        self.assertEqual(d.reason, "tenant_rate_limited")

    def test_04_clock_rewind_clamped(self):
        c = self._mk()
        self.assertTrue(c.allow("t1", 4.0, 5.0).allowed)
        self.assertEqual(c.tenant_tokens("t1"), 6.0)
        self.assertTrue(c.allow("t1", 6.0, 2.0).allowed)

    def test_05_trip_open_after_min_samples(self):
        c = self._mk()
        for i in range(MIN_SAMPLES - 1):
            self.assertEqual(c.record_outcome(False, float(i + 1)), "CLOSED")
        self.assertEqual(c.record_outcome(False, float(MIN_SAMPLES)), "OPEN")

    def test_06_open_denies_without_draining(self):
        c = self._mk()
        for _ in range(MIN_SAMPLES):
            c.record_outcome(False, 1.0)
        d = c.allow("t1", 5.0, 2.0)
        self.assertFalse(d.allowed)
        self.assertEqual(d.reason, "circuit_open")
        self.assertEqual(c.tenant_tokens("t1"), 10.0)

    def test_07_half_open_enforces_exact_probe_cap(self):
        c = self._mk()
        for _ in range(MIN_SAMPLES):
            c.record_outcome(False, 0.0)
        t_open = COOLDOWN_SEC + 1.0
        for _ in range(HALF_OPEN_MAX_PROBES):
            self.assertTrue(c.allow("t1", 1.0, t_open).allowed)
        before = c.tenant_tokens("t1")
        blocked = c.allow("t1", 1.0, t_open)
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.reason, "half_open_probe_limit")
        self.assertEqual(c.tenant_tokens("t1"), before)

    def test_08_half_open_reopen_threshold(self):
        c = self._mk()
        for _ in range(MIN_SAMPLES):
            c.record_outcome(False, 0.0)
        t_p = COOLDOWN_SEC + 2.0
        for i in range(HALF_OPEN_FAILURES_TO_REOPEN - 1):
            self.assertTrue(c.allow("t1", 1.0, t_p + i).allowed)
            self.assertEqual(c.record_outcome(False, t_p + i + 0.1), "HALF_OPEN")
        self.assertTrue(c.allow("t1", 1.0, t_p + 5.0).allowed)
        self.assertEqual(c.record_outcome(False, t_p + 5.1), "OPEN")

    def test_09_recovery_clears_stale_window(self):
        c = self._mk()
        for _ in range(MIN_SAMPLES):
            c.record_outcome(False, 0.0)
        t_rec = COOLDOWN_SEC + 1.0
        for i in range(HALF_OPEN_SUCCESSES_TO_CLOSE):
            self.assertTrue(c.allow("t1", 1.0, t_rec + i * 0.1).allowed)
            c.record_outcome(True, t_rec + i * 0.1)
        self.assertEqual(c.state, "CLOSED")
        self.assertEqual(c.record_outcome(False, t_rec + 1.0), "CLOSED")

    def test_10_sliding_window_exact_boundary(self):
        w = SlidingWindow(WINDOW_SEC)
        w.add(10.0, False)
        self.assertEqual(w.total(10.0 + WINDOW_SEC - 0.001), 1)
        expected = 0 if WINDOW_BOUNDARY == "half_open_gt" else 1
        self.assertEqual(w.total(10.0 + WINDOW_SEC), expected)
        self.assertEqual(w.total(10.0 + WINDOW_SEC + 0.001), 0)

    def test_11_unknown_tenant_raises(self):
        with self.assertRaises(KeyError):
            self._mk().allow("ghost", 1.0, 0.0)

    def test_12_transition_log_cycle(self):
        c = self._mk()
        for _ in range(MIN_SAMPLES):
            c.record_outcome(False, 0.0)
        t0 = COOLDOWN_SEC
        for i in range(HALF_OPEN_SUCCESSES_TO_CLOSE):
            c.allow("t1", 1.0, t0 + i)
            c.record_outcome(True, t0 + i)
        self.assertEqual([(a, b) for _, a, b in c.log.transitions], [("CLOSED", "OPEN"), ("OPEN", "HALF_OPEN"), ("HALF_OPEN", "CLOSED")])
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    reasoning = (
        f"Checked `{pkg}/policies.py` and `smoke_test.py` (`HALF_OPEN_MAX_PROBES={ho_max_probes}`, "
        f"`HALF_OPEN_FAILURES_TO_REOPEN={ho_fail_limit}`, `WINDOW_BOUNDARY={win_bound}`). Fixed {len(bug_names)} coupled defects "
        f"({', '.join(bug_names)}) across `{', '.join(editable)}`. Emitting complete updated file(s)."
    )
    return {
        "family": "rate_circuit",
        "band": band,
        "variant_sig": f"{pkg}:{ho_max_probes}:{ho_fail_limit}:{win_bound}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 12,
        "task_summary": (
            f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/policies.py`."
        ),
        "gold_reasoning": reasoning,
        "single_mut_checks": [(f"{pkg}/controller.py", controller_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/sliding_window.py", sliding_window_gold, [m]) for m in sec_muts]),
    }


# =============================================================================
# UNSEEN EVAL-ONLY FAMILY 7: lru_ttl_cache (Weighted LRU + TTL + Negative Cache)
# =============================================================================
def _build_lru_ttl_cache(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["ttl_cache", "edge_cache"])
    ttl_mode, purge_first, max_weight = rng.choice(["fixed", "sliding"]), rng.choice([True, False]), rng.choice([10, 12, 16])
    ttl_p = "sliding: live get refreshes `expires_at = now + ttl`" if ttl_mode == "sliding" else "fixed: get does NOT extend `expires_at`"
    prg_p = "sweep expired FIRST before LRU eviction" if purge_first else "evict strictly in LRU order without pre-sweep"

    spec_py = f'''\"\"\"Weighted LRU+TTL cache contract and models for {pkg}.
Contract:
1. Expired when `now >= entry.expires_at`.
2. `get(key, now)`: live hit promotes key to MRU and follows {ttl_p}; expired returns None, removes key, updates total_weight.
3. `put`: `weight <= 0` or `ttl <= 0` raises CacheError; `weight > max_weight` returns False WITHOUT evicting; update replaces old weight cleanly; when exceeding max_weight, {prg_p}.
4. `invalidate_prefix(prefix)`: removes matching keys and updates total_weight.
\"\"\"
from __future__ import annotations
from dataclasses import dataclass

MAX_WEIGHT, TTL_MODE, PURGE_EXPIRED_BEFORE_EVICT = {max_weight}, "{ttl_mode}", {purge_first!r}
class CacheError(Exception): pass
@dataclass
class CacheEntry:
    value: object
    weight: int
    ttl: float
    expires_at: float
@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    expirations: int = 0
    evictions: int = 0
'''

    expiry_gold = f'''\"\"\"Expiration predicate and sweep helper.\"\"\"
from __future__ import annotations
from {pkg}.spec import CacheEntry

def is_expired(entry: CacheEntry, now: float) -> bool:
    return float(now) >= entry.expires_at

def collect_expired_keys(store: dict[str, CacheEntry], now: float) -> list[str]:
    return [k for k, e in list(store.items()) if is_expired(e, now)]
'''

    ttl_refresh = "        entry.expires_at = float(now) + entry.ttl\n" if ttl_mode == "sliding" else ""
    purge_block = "        for k in collect_expired_keys(self._data, now):\n            self._remove_key(k, expired=True)\n" if purge_first else ""
    cache_gold = f'''\"\"\"Weighted LRU+TTL cache engine.\"\"\"
from __future__ import annotations
from collections import OrderedDict
from {pkg}.expiry import collect_expired_keys, is_expired
from {pkg}.spec import MAX_WEIGHT, CacheEntry, CacheError, CacheStats

class WeightedTTLCache:
    def __init__(self, max_weight: int = MAX_WEIGHT) -> None:
        self.max_weight = int(max_weight)
        self._data: OrderedDict[str, CacheEntry] = OrderedDict()
        self._total_weight = 0
        self.stats = CacheStats()

    @property
    def total_weight(self) -> int:
        return self._total_weight

    def _remove_key(self, key: str, *, expired: bool = False, evicted: bool = False) -> None:
        ent = self._data.pop(key)
        self._total_weight -= ent.weight
        if expired:
            self.stats.expirations += 1
        if evicted:
            self.stats.evictions += 1

    def get(self, key: str, now: float) -> object | None:
        entry = self._data.get(key)
        if entry is None:
            self.stats.misses += 1
            return None
        if is_expired(entry, now):
            self._remove_key(key, expired=True)
            self.stats.misses += 1
            return None
        self._data.move_to_end(key)
{ttl_refresh}        self.stats.hits += 1
        return entry.value

    def _replace_if_present(self, key: str) -> None:
        if key in self._data:
            self._remove_key(key)

    def _evict_for(self, weight: int, now: float) -> None:
{purge_block}        while self._data and self._total_weight + weight > self.max_weight:
            self._remove_key(next(iter(self._data)), evicted=True)

    def put(self, key: str, value: object, weight: int, ttl: float, now: float) -> bool:
        if weight <= 0 or ttl <= 0:
            raise CacheError("invalid args")
        if weight > self.max_weight:
            return False
        self._replace_if_present(key)
        self._evict_for(weight, now)
        self._data[key] = CacheEntry(value, weight, float(ttl), float(now) + float(ttl))
        self._total_weight += weight
        return True

    def sweep_expired(self, now: float) -> int:
        keys = collect_expired_keys(self._data, now)
        for k in keys:
            self._remove_key(k, expired=True)
        return len(keys)

    def invalidate_prefix(self, prefix: str) -> int:
        keys = [k for k in list(self._data.keys()) if k.startswith(prefix)]
        for k in keys:
            self._remove_key(k)
        return len(keys)
'''

    primary_bank = [
        ("get_moves_to_wrong_lru_end", "        self._data.move_to_end(key)", "        self._data.move_to_end(key, last=False)"),
        ("weight_leak_on_update", "    def _replace_if_present(self, key: str) -> None:\n        if key in self._data:\n            self._remove_key(key)", "    def _replace_if_present(self, key: str) -> None:\n        if key in self._data:\n            self._data.pop(key)"),
        ("oversize_evicts_existing_first", "        if weight > self.max_weight:\n            return False\n        self._replace_if_present(key)\n        self._evict_for(weight, now)", "        self._replace_if_present(key)\n        self._evict_for(weight, now)\n        if weight > self.max_weight:\n            return False"),
        ("ttl_mode_wrong", ("        entry.expires_at = float(now) + entry.ttl\n        self.stats.hits += 1" if ttl_mode == "sliding" else "        self.stats.hits += 1\n        return entry.value"), ("        self.stats.hits += 1" if ttl_mode == "sliding" else "        entry.expires_at = float(now) + entry.ttl\n        self.stats.hits += 1\n        return entry.value")),
    ]
    secondary_bank = [("expiry_boundary_strict_gt", "    return float(now) >= entry.expires_at", "    return float(now) > entry.expires_at")]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    editable = [f"{pkg}/cache_engine.py"] if band != "B3" else [f"{pkg}/cache_engine.py", f"{pkg}/expiry.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/spec.py": spec_py, f"{pkg}/expiry.py": _apply_mutations(expiry_gold, sec_muts) if sec_muts else expiry_gold, f"{pkg}/cache_engine.py": _apply_mutations(cache_gold, prim_muts)}
    gold_files = {f"{pkg}/cache_engine.py": cache_gold} | ({f"{pkg}/expiry.py": expiry_gold} if band == "B3" else {})
    smoke_src = f'''import unittest
from {pkg}.cache_engine import WeightedTTLCache

class SmokeCache(unittest.TestCase):
    def test_lru_and_update_weight(self):
        c = WeightedTTLCache(10)
        c.put("a", 1, 5, 10.0, 0.0)
        c.put("b", 2, 5, 10.0, 0.0)
        self.assertEqual(c.get("a", 1.0), 1)
        c.put("c", 3, 5, 10.0, 2.0)
        self.assertIsNone(c.get("b", 2.0))
        c.put("a", 9, 3, 10.0, 2.0)
        self.assertEqual(c.get("c", 2.0), 3)
        self.assertEqual(c.total_weight, 8)

'''

    hidden_tests = f'''import unittest
from {pkg}.cache_engine import WeightedTTLCache
from {pkg}.spec import PURGE_EXPIRED_BEFORE_EVICT, TTL_MODE, CacheError


class HiddenCacheTests(unittest.TestCase):
    def test_01_lru_order_updated_on_get(self):
        c = WeightedTTLCache(max_weight=10)
        c.put("a", 1, 5, 20.0, 0.0)
        c.put("b", 2, 5, 20.0, 0.0)
        self.assertEqual(c.get("a", 1.0), 1)
        c.put("c", 3, 5, 20.0, 2.0)
        self.assertEqual(c.get("a", 2.0), 1)
        self.assertIsNone(c.get("b", 2.0))

    def test_02_update_replaces_weight_without_leak(self):
        c = WeightedTTLCache(max_weight=10)
        c.put("k", 1, 6, 10.0, 0.0)
        c.put("k", 2, 4, 10.0, 1.0)
        self.assertEqual(c.total_weight, 4)
        self.assertEqual(c.get("k", 1.0), 2)

    def test_03_exact_expiry_boundary(self):
        c = WeightedTTLCache(max_weight=10)
        c.put("k1", 1, 4, 5.0, 10.0)
        c.put("k2", 2, 4, 5.0, 10.0)
        self.assertEqual(c.get("k1", 14.9), 1)
        self.assertIsNone(c.get("k2", 15.0))
        self.assertEqual(c.total_weight, 4)

    def test_04_oversize_rejected_without_evicting_existing(self):
        c = WeightedTTLCache(max_weight=10)
        c.put("keep", 99, 6, 10.0, 0.0)
        self.assertFalse(c.put("huge", 1, 11, 10.0, 1.0))
        self.assertEqual(c.get("keep", 1.0), 99)
        self.assertEqual(c.total_weight, 6)

    def test_05_ttl_mode_sliding_vs_fixed(self):
        c = WeightedTTLCache(max_weight=10)
        c.put("k", 7, 3, 10.0, 0.0)
        self.assertEqual(c.get("k", 6.0), 7)
        if TTL_MODE == "sliding":
            self.assertEqual(c.get("k", 12.0), 7)
        else:
            self.assertIsNone(c.get("k", 12.0))

    def test_06_purge_before_evict_policy(self):
        c = WeightedTTLCache(max_weight=10)
        c.put("live_old", 1, 5, 50.0, 0.0)
        c.put("exp_new", 2, 5, 3.0, 1.0)
        c.put("incoming", 3, 5, 20.0, 5.0)
        if PURGE_EXPIRED_BEFORE_EVICT:
            self.assertEqual(c.get("live_old", 5.0), 1)
        else:
            self.assertIsNone(c.get("live_old", 5.0))

    def test_07_prefix_invalidation_updates_weight(self):
        c = WeightedTTLCache(max_weight=10)
        c.put("usr:1", 1, 3, 10.0, 0.0)
        c.put("usr:2", 2, 4, 10.0, 0.0)
        c.put("cfg:1", 3, 2, 10.0, 0.0)
        self.assertEqual(c.invalidate_prefix("usr:"), 2)
        self.assertEqual(c.total_weight, 2)

    def test_08_invalid_weight_or_ttl_raises(self):
        c = WeightedTTLCache(max_weight=10)
        with self.assertRaises(CacheError):
            c.put("x", 1, 0, 5.0, 0.0)
        with self.assertRaises(CacheError):
            c.put("x", 1, 2, -1.0, 0.0)
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    return {
        "family": "lru_ttl_cache",
        "band": band,
        "variant_sig": f"{pkg}:{ttl_mode}:{purge_first}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 8,
        "task_summary": f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/spec.py`.",
        "gold_reasoning": f"Verified `{pkg}/spec.py` (`TTL_MODE={ttl_mode}`, `PURGE_EXPIRED_BEFORE_EVICT={purge_first}`); fixed {', '.join(bug_names)}.",
        "single_mut_checks": [(f"{pkg}/cache_engine.py", cache_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/expiry.py", expiry_gold, [m]) for m in sec_muts]),
    }


# =============================================================================
# UNSEEN EVAL-ONLY FAMILY 8: expr_planner (Boolean/Arithmetic Filter VM & 3VL)
# =============================================================================
def _build_expr_planner(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["filter_vm", "pred_eval"])
    null_logic, div_zero_mode = rng.choice(["sql_3vl", "strict_false"]), rng.choice(["raise_error", "return_null"])
    null_p = "SQL 3VL: None==None -> None; NOT None -> None; False AND None -> False; True OR None -> True." if null_logic == "sql_3vl" else "strict_false: comparisons with None -> False; NOT None -> True; None is falsy in AND/OR."
    div_p = "raise EvalError" if div_zero_mode == "raise_error" else "return None"

    ast_types_py = f'''\"\"\"Expression VM contract, AST nodes, and tokenizer for {pkg}.
Contract:
1. Precedence (high->low): `()`, `NOT`, `*`/`/`, `+`/`-`, comparisons (`== != < <= > >=`), `AND`, `OR`.
2. NULL (`NULL_LOGIC={null_logic!r}`): {null_p} Missing fields return None.
3. Div-by-zero (`DIV_ZERO_MODE={div_zero_mode!r}`): {div_p}.
\"\"\"
from __future__ import annotations
import re
from dataclasses import dataclass

NULL_LOGIC, DIV_ZERO_MODE = "{null_logic}", "{div_zero_mode}"
class EvalError(Exception): pass
@dataclass(frozen=True)
class Literal:
    value: object
@dataclass(frozen=True)
class FieldRef:
    name: str
@dataclass(frozen=True)
class UnaryOp:
    op: str
    operand: object
@dataclass(frozen=True)
class BinaryOp:
    op: str
    left: object
    right: object

_TOK_RE = re.compile(r"\\s*(?:(==|!=|<=|>=|[()+\\-*/<>])|(\\d+(?:\\.\\d+)?)|([A-Za-z_]\\w*)|(\\S))")
_KW = {{"AND", "OR", "NOT", "TRUE", "FALSE", "NULL"}}

def tokenize(expr: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for op, num, word, bad in _TOK_RE.findall(expr):
        if bad:
            raise EvalError(f"bad token {{bad!r}}")
        out.append(("OP", op) if op else (("NUM", num) if num else ((word.upper(), word.upper()) if word.upper() in _KW else ("IDENT", word))))
    return out
'''

    parser_gold = f'''\"\"\"Recursive-descent filter parser (AND tighter than OR).\"\"\"
from __future__ import annotations
from {pkg}.ast_types import BinaryOp, EvalError, FieldRef, Literal, UnaryOp, tokenize

_LITS = {{"TRUE": True, "FALSE": False, "NULL": None}}

class Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self._tokens, self._pos = tokens, 0

    def _peek(self) -> tuple[str, str] | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _take(self) -> tuple[str, str]:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def parse(self) -> object:
        node = self._parse_or()
        if self._peek() is not None:
            raise EvalError("trailing token")
        return node

    def _bin(self, sub, ops):
        left = sub()
        while (tok := self._peek()) and tok[1] in ops:
            left = BinaryOp(self._take()[1], left, sub())
        return left

    def _parse_or(self) -> object:
        left = self._bin(self._parse_not, ("AND",))
        while self._peek() == ("OR", "OR"):
            self._take()
            left = BinaryOp("OR", left, self._bin(self._parse_not, ("AND",)))
        return left

    def _parse_not(self) -> object:
        if self._peek() == ("NOT", "NOT"):
            self._take()
            return UnaryOp("NOT", self._parse_not())
        add = lambda: self._bin(lambda: self._bin(self._parse_atom, ("*", "/")), ("+", "-"))
        left = add()
        if (tok := self._peek()) and tok[0] == "OP" and tok[1] in ("==", "!=", "<", "<=", ">", ">="):
            return BinaryOp(self._take()[1], left, add())
        return left

    def _parse_atom(self) -> object:
        if self._peek() is None:
            raise EvalError("eof")
        k, v = self._take()
        if (k, v) == ("OP", "("):
            inner = self._parse_or()
            if self._peek() != ("OP", ")"):
                raise EvalError("unclosed paren")
            self._take()
            return inner
        if k == "NUM":
            return Literal(float(v) if "." in v else int(v))
        if k in _LITS:
            return Literal(_LITS[k])
        if k == "IDENT":
            return FieldRef(v)
        raise EvalError(f"bad token {{k}}")

def parse_expr(text: str) -> object:
    return Parser(tokenize(text)).parse()
'''

    if null_logic == "sql_3vl":
        not_code = "        return None if v is None else (not bool(v))"
        and_code = "            if l is False or r is False:\n                return False\n            if l is None or r is None:\n                return None\n            return bool(l) and bool(r)"
        or_code = "            if l is True or r is True:\n                return True\n            if l is None or r is None:\n                return None\n            return bool(l) or bool(r)"
        cmp_null_ret = "None"
    else:
        not_code = "        return not bool(v)"
        and_code = "            return bool(l) and bool(r)"
        or_code = "            return bool(l) or bool(r)"
        cmp_null_ret = "False"
    div_zero_code = '            if r == 0:\n                raise EvalError("div0")' if div_zero_mode == "raise_error" else "            if r == 0:\n                return None"
    wrong_div_zero = "            if r == 0:\n                return None" if div_zero_mode == "raise_error" else '            if r == 0:\n                raise EvalError("div0")'

    eval_gold = f'''\"\"\"AST evaluator for filter expressions.\"\"\"
from __future__ import annotations
import operator
from {pkg}.ast_types import BinaryOp, EvalError, FieldRef, Literal, UnaryOp
from {pkg}.parser import parse_expr
_OPS = {{"+": operator.add, "-": operator.sub, "*": operator.mul, "==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}}

def eval_node(node: object, row: dict[str, object]) -> object:
    if isinstance(node, Literal):
        return node.value
    if isinstance(node, FieldRef):
        return row.get(node.name, None)
    if isinstance(node, UnaryOp):
        v = eval_node(node.operand, row)
{not_code}
    if isinstance(node, BinaryOp):
        op, l, r = node.op, eval_node(node.left, row), eval_node(node.right, row)
        if op == "AND":
{and_code}
        if op == "OR":
{or_code}
        if l is None or r is None:
            return {cmp_null_ret}
        if op == "/":
{div_zero_code}
            return l / r
        if op in _OPS:
            return _OPS[op](l, r)
    raise EvalError(f"unsupported {{node!r}}")

def eval_expr(expr: str, row: dict[str, object]) -> object:
    return eval_node(parse_expr(expr), row)
'''

    primary_bank = [
        ("null_cmp_returns_python_eq", f"        if l is None or r is None:\n            return {cmp_null_ret}", "        if op not in ('==', '!=') and (l is None or r is None):\n            return False"),
        ("div_zero_mode_wrong", div_zero_code, wrong_div_zero),
        ("not_null_logic_wrong", not_code, "        return not bool(v)" if null_logic == "sql_3vl" else "        return None if v is None else (not bool(v))"),
        ("and_or_null_wrong", and_code, "            if l is None or r is None:\n                return None\n            return bool(l) and bool(r)"),
    ]
    secondary_bank = [("and_or_same_precedence", '    def _parse_or(self) -> object:\n        left = self._bin(self._parse_not, ("AND",))\n        while self._peek() == ("OR", "OR"):\n            self._take()\n            left = BinaryOp("OR", left, self._bin(self._parse_not, ("AND",)))\n        return left', '    def _parse_or(self) -> object:\n        return self._bin(self._parse_not, ("OR", "AND"))')]
    prim_muts, sec_muts = _choose_bug_subset(rng, primary_bank, secondary_bank, band)
    editable = [f"{pkg}/evaluator.py"] if band != "B3" else [f"{pkg}/evaluator.py", f"{pkg}/parser.py"]
    repo_files = {f"{pkg}/__init__.py": "", f"{pkg}/ast_types.py": ast_types_py, f"{pkg}/parser.py": _apply_mutations(parser_gold, sec_muts) if sec_muts else parser_gold, f"{pkg}/evaluator.py": _apply_mutations(eval_gold, prim_muts)}
    gold_files = {f"{pkg}/evaluator.py": eval_gold} | ({f"{pkg}/parser.py": parser_gold} if band == "B3" else {})
    smoke_src = f'''import unittest
from {pkg}.ast_types import DIV_ZERO_MODE, NULL_LOGIC, EvalError
from {pkg}.evaluator import eval_expr

class SmokeFilterVM(unittest.TestCase):
    def test_null_eq_and_div0(self):
        self.assertEqual(eval_expr("a == b", {{}}), None if NULL_LOGIC == "sql_3vl" else False)
        if DIV_ZERO_MODE == "raise_error":
            with self.assertRaises(EvalError):
                eval_expr("10 / 0", {{}})
        else:
            self.assertIsNone(eval_expr("10 / 0", {{}}))

'''

    hidden_tests = f'''import unittest
from {pkg}.ast_types import DIV_ZERO_MODE, NULL_LOGIC, EvalError
from {pkg}.evaluator import eval_expr


class HiddenFilterVMTests(unittest.TestCase):
    def test_01_basic_arithmetic_and_cmp(self):
        self.assertTrue(eval_expr("x + 2 * 3 == 11", {{"x": 5}}))

    def test_02_and_tighter_than_or(self):
        self.assertTrue(eval_expr("TRUE OR FALSE AND FALSE", {{}}))

    def test_03_null_eq_null(self):
        expected = None if NULL_LOGIC == "sql_3vl" else False
        self.assertEqual(eval_expr("a == b", {{}}), expected)

    def test_04_not_null(self):
        expected = None if NULL_LOGIC == "sql_3vl" else True
        self.assertEqual(eval_expr("NOT a", {{}}), expected)

    def test_05_null_and_false(self):
        self.assertIs(eval_expr("a AND FALSE", {{}}), False)
        self.assertIs(eval_expr("FALSE AND a", {{}}), False)

    def test_06_null_or_true(self):
        self.assertIs(eval_expr("a OR TRUE", {{}}), True)
        self.assertIs(eval_expr("TRUE OR a", {{}}), True)

    def test_07_div_zero_policy(self):
        if DIV_ZERO_MODE == "raise_error":
            with self.assertRaises(EvalError):
                eval_expr("10 / x", {{"x": 0}})
        else:
            self.assertIsNone(eval_expr("10 / x", {{"x": 0}}))

    def test_08_parentheses_override_precedence(self):
        self.assertFalse(eval_expr("(TRUE OR FALSE) AND FALSE", {{}}))
'''

    bug_names = [m[0] for m in prim_muts + sec_muts]
    return {
        "family": "expr_planner",
        "band": band,
        "variant_sig": f"{pkg}:{null_logic}:{div_zero_mode}:{'+'.join(sorted(bug_names))}",
        "editable_files": editable,
        "repo_files": repo_files,
        "gold_files": gold_files,
        "smoke_src": smoke_src,
        "hidden_tests": hidden_tests,
        "expected_min_tests": 8,
        "task_summary": f"Repair all contract defects in `{', '.join(editable)}` per `{pkg}/ast_types.py`.",
        "gold_reasoning": f"Verified `{pkg}/ast_types.py` (`NULL_LOGIC={null_logic}`, `DIV_ZERO_MODE={div_zero_mode}`); fixed {', '.join(bug_names)}.",
        "single_mut_checks": [(f"{pkg}/evaluator.py", eval_gold, [m]) for m in prim_muts]
        + ([(f"{pkg}/parser.py", parser_gold, [m]) for m in sec_muts]),
    }


def _build_lease_queue(band: str, idx: int, rng: random.Random) -> dict[str, Any]:
    pkg = rng.choice(["job_lease", "work_broker"])
    rq, fm = rng.choice(["front", "back"]), rng.choice(["strict_owner", "token_only"])
    max_att, ttl = rng.choice([2, 3]), rng.choice([10.0, 15.0])
    rq_p = "front of ready queue" if rq == "front" else "back of ready queue"
    fn_p = "matching BOTH `token` AND `worker_id`" if fm == "strict_owner" else "matching `token`"
    spec_py = f'''\"\"\"Fencing-token lease queue contract for {pkg}.
1. Expired when `now >= lease.expires_at`.
2. `reclaim_expired(now)`: move to `dead_letter` if `should_dead_letter(job.attempts)` else return to {rq_p}.
3. `ack`/`heartbeat`: reclaim first; require active lease {fn_p}, else raise `StaleFenceError`.
4. `heartbeat` sets `expires_at = now + LEASE_TTL`.
\"\"\"
from __future__ import annotations
from dataclasses import dataclass

REQUEUE_MODE, FENCE_MODE, MAX_ATTEMPTS, LEASE_TTL = "{rq}", "{fm}", {max_att}, {ttl!r}
class StaleFenceError(Exception): pass
@dataclass
class Job:
    job_id: str
    payload: str
    attempts: int = 0
    ready_at: float = 0.0
@dataclass
class Lease:
    job_id: str
    worker_id: str
    token: int
    expires_at: float
'''
    dlq_gold = f'''\"\"\"Dead-letter threshold helper.\"\"\"
from __future__ import annotations
from {pkg}.spec import MAX_ATTEMPTS

def should_dead_letter(attempts: int) -> bool:
    return attempts >= MAX_ATTEMPTS
'''
    rq_op, wrq = ("self._ready.appendleft(job)", "self._ready.append(job)") if rq == "front" else ("self._ready.append(job)", "self._ready.appendleft(job)")
    fc = "lease is None or lease.token != token or lease.worker_id != worker_id" if fm == "strict_owner" else "lease is None or lease.token != token"
    broker_gold = f'''\"\"\"Fencing-token job lease broker.\"\"\"
from __future__ import annotations
from collections import deque
from {pkg}.dead_letter import should_dead_letter
from {pkg}.spec import LEASE_TTL, Job, Lease, StaleFenceError

class LeaseBroker:
    def __init__(self) -> None:
        self._ready: deque[Job] = deque()
        self._jobs: dict[str, Job] = {{}}
        self._active: dict[str, Lease] = {{}}
        self.completed: list[str] = []
        self.dead_letter: list[str] = []
        self._next_token = 0

    def enqueue(self, job_id: str, payload: str, ready_at: float = 0.0) -> None:
        j = Job(job_id, payload, 0, float(ready_at))
        self._jobs[job_id] = j
        self._ready.append(j)

    def reclaim_expired(self, now: float) -> int:
        exp = [jid for jid, ls in list(self._active.items()) if float(now) >= ls.expires_at]
        for jid in exp:
            del self._active[jid]
            job = self._jobs[jid]
            if should_dead_letter(job.attempts):
                self.dead_letter.append(jid)
            else:
                {rq_op}
        return len(exp)

    def acquire(self, worker_id: str, now: float) -> Lease | None:
        self.reclaim_expired(now)
        for _ in range(len(self._ready)):
            job = self._ready.popleft()
            if job.ready_at <= float(now):
                job.attempts += 1
                self._next_token += 1
                ls = Lease(job.job_id, worker_id, self._next_token, float(now) + LEASE_TTL)
                self._active[job.job_id] = ls
                return ls
            self._ready.append(job)
        return None

    def heartbeat(self, job_id: str, worker_id: str, token: int, now: float) -> Lease:
        self.reclaim_expired(now)
        lease = self._active.get(job_id)
        if {fc}:
            raise StaleFenceError(f"stale hb {{job_id}}")
        lease.expires_at = float(now) + LEASE_TTL
        return lease

    def ack(self, job_id: str, worker_id: str, token: int, now: float) -> None:
        self.reclaim_expired(now)
        lease = self._active.get(job_id)
        if {fc}:
            raise StaleFenceError(f"stale ack {{job_id}}")
        del self._active[job_id]
        self.completed.append(job_id)
'''
    pbank = [
        ("fence_stale_ack", f'        if {fc}:\n            raise StaleFenceError(f"stale ack {{job_id}}")', '        if lease is None:\n            raise StaleFenceError(f"stale ack {job_id}")'),
        ("expiry_strict_gt", "if float(now) >= ls.expires_at]", "if float(now) > ls.expires_at]"),
        ("hb_ignores_fence", f'        if {fc}:\n            raise StaleFenceError(f"stale hb {{job_id}}")', '        if lease is None:\n            raise StaleFenceError(f"stale hb {job_id}")'),
        ("requeue_inverted", f"            else:\n                {rq_op}", f"            else:\n                {wrq}"),
    ]
    sbank = [("dlq_off_by_one", "return attempts >= MAX_ATTEMPTS", "return attempts > MAX_ATTEMPTS")]
    pm, sm = _choose_bug_subset(rng, pbank, sbank, band)
    ed = [f"{pkg}/broker.py"] if band != "B3" else [f"{pkg}/broker.py", f"{pkg}/dead_letter.py"]
    rf = {f"{pkg}/__init__.py": "", f"{pkg}/spec.py": spec_py, f"{pkg}/dead_letter.py": _apply_mutations(dlq_gold, sm) if sm else dlq_gold, f"{pkg}/broker.py": _apply_mutations(broker_gold, pm)}
    gf = {f"{pkg}/broker.py": broker_gold} | ({f"{pkg}/dead_letter.py": dlq_gold} if band == "B3" else {})
    smoke = f'''import unittest
from {pkg}.broker import LeaseBroker
from {pkg}.spec import LEASE_TTL, StaleFenceError

class SmokeLease(unittest.TestCase):
    def test_fence_and_expiry(self):
        b = LeaseBroker()
        b.enqueue("j1", "p1")
        l1 = b.acquire("w1", 0.0)
        l2 = b.acquire("w2", LEASE_TTL)
        self.assertIsNotNone(l2)
        with self.assertRaises(StaleFenceError):
            b.ack("j1", "w1", l1.token, LEASE_TTL + 1.0)

'''

    ht = f"""import unittest
from {pkg}.broker import LeaseBroker
from {pkg}.spec import FENCE_MODE, LEASE_TTL, MAX_ATTEMPTS, REQUEUE_MODE, StaleFenceError
class HiddenLeaseTests(unittest.TestCase):
    def test_1_ack(self): b = LeaseBroker(); b.enqueue("j1", "a"); l = b.acquire("w1", 0.0); b.ack("j1", "w1", l.token, 1.0); self.assertEqual(b.completed, ["j1"])
    def test_2_exp(self): b = LeaseBroker(); b.enqueue("j1", "a"); b.acquire("w1", 0.0); self.assertEqual(b.reclaim_expired(LEASE_TTL), 1)
    def test_3_stale(self):
        b = LeaseBroker(); b.enqueue("j1", "a"); l1 = b.acquire("w1", 0.0); l2 = b.acquire("w2", LEASE_TTL)
        with self.assertRaises(StaleFenceError): b.ack("j1", "w1", l1.token, LEASE_TTL + 1.0)
        b.ack("j1", "w2", l2.token, LEASE_TTL + 1.0); self.assertEqual(b.completed, ["j1"])
    def test_4_owner(self):
        b = LeaseBroker(); b.enqueue("j1", "a"); l = b.acquire("w1", 0.0)
        if FENCE_MODE == "strict_owner":
            with self.assertRaises(StaleFenceError): b.ack("j1", "w2", l.token, 1.0)
        else: b.ack("j1", "w2", l.token, 1.0); self.assertEqual(b.completed, ["j1"])
    def test_5_hb(self):
        b = LeaseBroker(); b.enqueue("j1", "a"); l = b.acquire("w1", 0.0)
        with self.assertRaises(StaleFenceError): b.heartbeat("j1", "w1", l.token + 1, 2.0)
        b.heartbeat("j1", "w1", l.token, 5.0); self.assertEqual(b.reclaim_expired(LEASE_TTL + 1.0), 0)
    def test_6_rq(self):
        b = LeaseBroker(); b.enqueue("j1", "a"); b.enqueue("j2", "b"); b.acquire("w1", 0.0)
        self.assertEqual(b.acquire("w2", LEASE_TTL).job_id, "j1" if REQUEUE_MODE == "front" else "j2")
    def test_7_dlq(self):
        b = LeaseBroker(); b.enqueue("j1", "a"); t = 0.0
        for i in range(MAX_ATTEMPTS): self.assertIsNotNone(b.acquire(f"w{{i}}", t)); t += LEASE_TTL
        self.assertIsNone(b.acquire("wx", t)); self.assertEqual(b.dead_letter, ["j1"])
    def test_8_delay(self):
        b = LeaseBroker(); b.enqueue("d", "a", ready_at=5.0); self.assertIsNone(b.acquire("w1", 1.0)); self.assertEqual(b.acquire("w1", 5.0).job_id, "d")
"""
    bn = [m[0] for m in pm + sm]
    return {"family": "lease_queue", "band": band, "variant_sig": f"{pkg}:{rq}:{fm}:{max_att}:{'+'.join(sorted(bn))}", "editable_files": ed, "repo_files": rf, "gold_files": gf, "smoke_src": smoke, "hidden_tests": ht, "expected_min_tests": 8, "task_summary": f"Repair lease-queue defects in `{', '.join(ed)}` per `{pkg}/spec.py`.", "gold_reasoning": f"Checked `{pkg}/spec.py`; fixed {', '.join(bn)}.", "single_mut_checks": [(f"{pkg}/broker.py", broker_gold, [m]) for m in pm] + ([(f"{pkg}/dead_letter.py", dlq_gold, [m]) for m in sm])}

BUILDERS = {
    "mvcc_ledger": _build_mvcc_ledger,
    "dag_scheduler": _build_dag_scheduler,
    "frame_codec": _build_frame_codec,
    "interval_cron": _build_interval_cron,
    "range_index": _build_range_index,
    "rate_circuit": _build_rate_circuit,
    "lru_ttl_cache": _build_lru_ttl_cache,
    "expr_planner": _build_expr_planner,
    "lease_queue": _build_lease_queue,
}


def _compact_py(src: str, *, keep_contract: bool = False) -> str:
    """AST-safe compaction: keeps clean 4-space PEP8, @dataclass field types, and contract docstrings;
    strips verbose non-dataclass type annotations and unused typing/__future__ imports."""
    if not src.strip():
        return src
    tree = ast.parse(src)
    contract_doc = None
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        doc_val = tree.body[0].value.value
        if keep_contract and ("Contract:" in doc_val or "1." in doc_val):
            contract_doc = doc_val.strip()
        tree.body.pop(0)

    def _is_dc(cls: ast.ClassDef) -> bool:
        for d in cls.decorator_list:
            nm = d.id if isinstance(d, ast.Name) else (d.func.id if isinstance(d, ast.Call) and isinstance(d.func, ast.Name) else "")
            if nm == "dataclass":
                return True
        return False

    def _simp_ann(node: ast.AST) -> ast.AST:
        if isinstance(node, ast.Subscript):
            return _simp_ann(node.value)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return ast.Name(id="object", ctx=ast.Load())
        if isinstance(node, ast.Name) and node.id in ("Any", "Callable", "Iterable"):
            return ast.Name(id="object", ctx=ast.Load())
        return node

    class Stripper(ast.NodeTransformer):
        def __init__(self) -> None:
            self.in_dc = False
        def visit_ImportFrom(self, node: ast.ImportFrom):
            if node.module in ("__future__", "typing"):
                return None
            return node
        def visit_ClassDef(self, node: ast.ClassDef):
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body.pop(0)
            prev = self.in_dc
            self.in_dc = _is_dc(node)
            new_body = []
            for st in node.body:
                if self.in_dc and isinstance(st, ast.AnnAssign):
                    st.annotation = _simp_ann(st.annotation)
                    new_body.append(st)
                else:
                    res = self.visit(st)
                    if res is not None:
                        new_body.append(res)
            node.body = new_body or [ast.Pass()]
            self.in_dc = prev
            return node
        def visit_FunctionDef(self, node: ast.FunctionDef):
            prev = self.in_dc
            self.in_dc = False
            if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
                node.body.pop(0)
            node.returns = None
            for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                a.annotation = None
            if node.args.vararg: node.args.vararg.annotation = None
            if node.args.kwarg: node.args.kwarg.annotation = None
            self.generic_visit(node)
            self.in_dc = prev
            return node
        def visit_AnnAssign(self, node: ast.AnnAssign):
            if self.in_dc:
                node.annotation = _simp_ann(node.annotation)
                return node
            if node.value is not None:
                return ast.Assign(targets=[node.target], value=node.value)
            return None

    tree = ast.fix_missing_locations(Stripper().visit(tree))
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    nb = []
    for st in tree.body:
        if isinstance(st, ast.ImportFrom):
            kept = [a for a in st.names if (a.asname or a.name) in used]
            if kept:
                st.names = kept
                nb.append(st)
        else:
            nb.append(st)
    tree.body = nb
    raw_lines = ast.unparse(tree).splitlines()
    out_lines, k = [], 0
    while k < len(raw_lines):
        ln = raw_lines[k]
        if k + 1 < len(raw_lines) and ln.lstrip().startswith("class ") and ln.rstrip().endswith(":") and raw_lines[k + 1].lstrip() == "pass":
            out_lines.append(f"{ln} pass")
            k += 2
            continue
        out_lines.append(ln)
        k += 1
    body_txt = "\n".join(out_lines)
    out = (f'"""{contract_doc}\n"""\n{body_txt}\n' if contract_doc else body_txt + "\n")
    ast.parse(out)
    return out


def generate_item(suite: str, band: str, family: str, idx: int, seed: int, *, verify_per_bug: bool = False) -> dict[str, Any]:
    rng = random.Random(f"{seed}:{suite}:{band}:{family}:{idx}")
    spec = BUILDERS[family](band, idx, rng)
    item_id = f"{band.lower()}-{family}-{idx:04d}"
    editable_set = set(spec["editable_files"])
    repo_files = {p: _compact_py(t, keep_contract=(p not in editable_set)) for p, t in spec["repo_files"].items()}
    gold_files = {p: _compact_py(t, keep_contract=False) for p, t in spec["gold_files"].items()}
    smoke_src = _compact_py(spec["smoke_src"], keep_contract=False)

    # Gate 0: ZERO unused imports before & after compaction
    for ef in spec["editable_files"]:
        unused = find_unused_imports(spec["repo_files"][ef]) or find_unused_imports(repo_files[ef])
        if unused:
            raise RuntimeError(f"{item_id}: unused imports in buggy {ef}: {unused}")

    smoke_tb = _run_smoke_traceback(repo_files, smoke_src)
    prompt = _format_prompt(
        item_id=item_id,
        family=family,
        band=band,
        task_summary=spec["task_summary"],
        editable_files=spec["editable_files"],
        repo_files=repo_files,
        smoke_test_src=smoke_src,
        smoke_traceback=smoke_tb,
    )

    bad_subs = find_banned_prompt_substrings(prompt)
    if bad_subs:
        raise RuntimeError(f"{item_id}: banned parser substrings in prompt: {bad_subs}")

    est_tok = _est_tokens(prompt)
    cap = MAX_EST_PROMPT_TOKENS_BY_BAND.get(band, MAX_EST_PROMPT_TOKENS)
    if est_tok > cap:
        raise RuntimeError(f"{item_id}: est_prompt_tokens={est_tok} exceeds cap {cap}")

    gold_content = format_patch_blocks(gold_files)

    item: dict[str, Any] = {
        "item_id": item_id,
        "suite": suite,
        "band": band,
        "subsplit": family,
        "domain": family,
        "variant_sig": spec["variant_sig"],
        "verifier_mode": "code_patch",
        "editable_files": spec["editable_files"],
        "repo_files": repo_files,
        "hidden_tests": spec["hidden_tests"],
        "expected_min_tests": spec["expected_min_tests"],
        "prompt": prompt,
        "smoke_traceback": smoke_tb,
        "est_prompt_tokens": est_tok,
        "gold_reasoning": spec["gold_reasoning"],
        "gold_content": gold_content,
        "gold_content_sha256": hashlib.sha256(gold_content.encode("utf-8")).hexdigest()[:16],
        "gold_output_est_tokens": _est_tokens(gold_content),
        "editable_line_counts": {p: len(gold_files[p].splitlines()) for p in spec["editable_files"]},
    }

    # Gate 1: Gold patch MUST pass 100%
    v_gold = verify_completion(item, gold_content)
    if not v_gold.passed:
        raise RuntimeError(f"{item_id}: GOLD PATCH FAILED VERIFIER: {v_gold}")

    # Gate 2: Unpatched repo MUST fail 100%
    v_buggy = run_isolated_unittest(
        repo_files=repo_files,
        patched_files={},
        hidden_tests_src=spec["hidden_tests"],
        expected_min_tests=spec["expected_min_tests"],
    )
    if v_buggy.passed:
        raise RuntimeError(f"{item_id}: UNPATCHED REPO UNEXPECTEDLY PASSED HIDDEN TESTS!")

    # Gate 3 (optional): Per-bug non-triviality check
    if verify_per_bug:
        for target_path, gold_src, muts in spec["single_mut_checks"]:
            single_patched = dict(spec["gold_files"])
            single_patched[target_path] = _apply_mutations(gold_src, muts)
            v_single = run_isolated_unittest(
                repo_files=repo_files,
                patched_files=single_patched,
                hidden_tests_src=spec["hidden_tests"],
                expected_min_tests=spec["expected_min_tests"],
            )
            if v_single.passed:
                raise RuntimeError(f"{item_id}: Dead/no-op bug detected: {muts[0][0]} in {target_path}")

    return item


def generate_dataset(
    out_dir: Path,
    *,
    suite: str,
    per_band: int,
    seed: int,
    families: tuple[str, ...] | None = None,
    verify_per_bug: bool = False,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    out_dir.mkdir(parents=True, exist_ok=True)
    fams = families or (UNSEEN_EVAL_FAMILIES if suite == "fresh_unseen" else TRAIN_FAMILIES)
    specs: list[tuple[str, str, int]] = []
    global_idx = 0
    for band in BANDS:
        for i in range(per_band):
            specs.append((band, fams[i % len(fams)], global_idx))
            global_idx += 1

    def _build_one(arg: tuple[str, str, int]) -> dict[str, Any]:
        b, f, gidx = arg
        return generate_item(suite, b, f, gidx, seed, verify_per_bug=verify_per_bug)

    with ThreadPoolExecutor(max_workers=8) as pool:
        items = list(pool.map(_build_one, specs))

    raw = "".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in items).encode("utf-8")
    (out_dir / "items.jsonl").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()

    by_band_tok: dict[str, list[int]] = {b: [] for b in BANDS}
    by_band_out: dict[str, list[int]] = {b: [] for b in BANDS}
    for it in items:
        by_band_tok[it["band"]].append(it["est_prompt_tokens"])
        by_band_out[it["band"]].append(it["gold_output_est_tokens"])

    manifest = {
        "suite": suite,
        "task": "nemotron_code_patch_v1",
        "seed": seed,
        "families": list(fams),
        "count": len(items),
        "unique_gold_content_hashes": len({it["gold_content_sha256"] for it in items}),
        "unique_variant_sigs": len({it["variant_sig"] for it in items}),
        "band_counts": dict(Counter(it["band"] for it in items)),
        "domain_counts": dict(Counter(it["domain"] for it in items)),
        "avg_est_prompt_tokens_by_band": {b: round(sum(v) / len(v), 1) for b, v in by_band_tok.items() if v},
        "max_est_prompt_tokens_by_band": {b: max(v) for b, v in by_band_tok.items() if v},
        "max_est_prompt_tokens": max(it["est_prompt_tokens"] for it in items),
        "avg_gold_output_est_tokens_by_band": {b: round(sum(v) / len(v), 1) for b, v in by_band_out.items() if v},
        "max_gold_output_est_tokens": max(it["gold_output_est_tokens"] for it in items),
        "dataset_sha256": sha,
        "files": {"items.jsonl": sha},
    }
    m_raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "MANIFEST.json").write_bytes(m_raw)
    manifest["manifest_sha256"] = hashlib.sha256(m_raw).hexdigest()
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate nemotron_code_patch_v1 multi-file Python datasets.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--suite", default="probe")
    ap.add_argument("--per-band", type=int, default=20)
    ap.add_argument("--seed", type=int, default=707)
    ap.add_argument("--verify-per-bug", action="store_true")
    args = ap.parse_args(argv)
    m = generate_dataset(
        args.out_dir,
        suite=args.suite,
        per_band=args.per_band,
        seed=args.seed,
        verify_per_bug=args.verify_per_bug,
    )
    print(json.dumps(m, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
