"""Synthesize plain-English method-order deductive <think> traces for frozen 360 train_sft1 items ($0, stdlib)."""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from code_patch_verifier import find_banned_prompt_substrings

STYLES = (
    "method_walkthrough",
    "contract_audit",
    "diagnostic_pass",
    "structured_review",
)
CONST_RE = re.compile(r"^([A-Z][A-Z0-9_]+(?:,\s*[A-Z][A-Z0-9_]+)*)\s*=\s*(.+)$")
FORBIDDEN_TRACE_PHRASES = (
    "->",
    "Hidden contract",
    "Hidden defect",
    "Root cause B",
    "Smoke-path defect",
    "Smoke-symptomatic",
)


def _clean_prose(text: str) -> str:
    return text.replace("->", " yields ").replace("=>", " yields ")


def _spec_info(it: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    ed = set(it["editable_files"])
    for path, src in sorted(it["repo_files"].items()):
        if path in ed or path.endswith("__init__.py"):
            continue
        doc = ast.get_docstring(ast.parse(src)) or ""
        if doc:
            clauses = [_clean_prose(ln.strip()) for ln in doc.splitlines() if ln.strip()]
            consts = []
            for ln in src.splitlines():
                m = CONST_RE.match(ln.strip())
                if m and "object()" not in m.group(2):
                    consts.append(f"{m.group(1)}={m.group(2)}")
            return path, clauses[:6], consts[:5]
    return "", [], []


def _extract_gold_files(gold_content: str) -> dict[str, str]:
    out: dict[str, str] = {}
    cur_path, cur_lines, in_blk = None, [], False
    for ln in gold_content.splitlines():
        if ln.startswith("```python"):
            in_blk, cur_path, cur_lines = True, None, []
        elif ln.startswith("```") and in_blk:
            if cur_path:
                out[cur_path] = "\n".join(cur_lines).rstrip() + "\n"
            in_blk = False
        elif in_blk:
            if cur_path is None and ln.startswith("# FILE:"):
                cur_path = ln.split("# FILE:", 1)[1].strip()
            else:
                cur_lines.append(ln)
    return out


def _top_level_units(src: str) -> list[tuple[str, int, int]]:
    """Top-level functions and direct class methods in exact source order (nested defs stay inside their parent)."""
    tree = ast.parse(src)
    units: list[tuple[str, int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for ch in node.body:
                if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    units.append((f"{node.name}.{ch.name}", ch.lineno, getattr(ch, "end_lineno", ch.lineno)))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            units.append((node.name, node.lineno, getattr(node, "end_lineno", node.lineno)))
    return units


def _file_imports(src: str) -> list[str]:
    out: list[str] = []
    for node in ast.parse(src).body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [a.asname or a.name for a in node.names]
            out.append(f"{mod} ({', '.join(names[:5])}{'...' if len(names) > 5 else ''})")
    return out


def _method_diffs(bug_src: str, gold_src: str) -> tuple[list[tuple[str, list[dict[str, str]]]], list[dict[str, str]]]:
    """Map every diff hunk to its enclosing top-level method in source order (plus any module-level diffs)."""
    bl, gl = bug_src.splitlines(), gold_src.splitlines()
    units = _top_level_units(bug_src)
    by_unit: dict[str, list[dict[str, str]]] = {u[0]: [] for u in units}
    mod_diffs: list[dict[str, str]] = []

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, bl, gl).get_opcodes():
        if tag == "equal":
            continue
        ln = min(max(i1 + 1, 1), max(1, len(bl)))
        owner = None
        for name, lo, hi in units:
            if lo <= ln <= hi:
                owner = name
                break
        old_s = " ; ".join(x.strip() for x in bl[i1:i2] if x.strip())[:170]
        new_s = " ; ".join(x.strip() for x in gl[j1:j2] if x.strip())[:170]
        rec = {"tag": tag, "old": old_s, "new": new_s}
        if owner is not None:
            by_unit[owner].append(rec)
        else:
            mod_diffs.append(rec)

    ordered = [(name, by_unit[name]) for name, _, _ in units]
    return ordered, mod_diffs


def _describe_diff_prose(scope: str, hunks: list[dict[str, str]], is_smoke: bool, style_idx: int) -> str:
    parts: list[str] = []
    for h in hunks:
        old_s, new_s, tag = h["old"], h["new"], h["tag"]
        if tag == "delete" or (old_s and not new_s):
            parts.append(f"currently executes an extra `{old_s}` that violates the contract, so that statement should be removed")
        elif tag == "insert" or (new_s and not old_s):
            parts.append(f"is missing `{new_s}`, which the contract requires here")
        else:
            if style_idx % 2 == 0:
                parts.append(f"currently uses `{old_s}`, which violates the required behavior; updating it to `{new_s}` satisfies the contract")
            else:
                parts.append(f"has `{old_s}` instead of `{new_s}`, breaking the contract rule for this path")
    joined = "; and ".join(parts)
    if is_smoke:
        return f"`{scope}` (directly implicated in the failing smoke test) {joined}."
    return f"`{scope}` {joined}."


def _summarize_clean_run(names: list[str], style_idx: int) -> str:
    if not names:
        return ""
    listed = ", ".join(f"`{m}`" for m in names)
    verb = "matches" if len(names) == 1 else "match"
    if style_idx % 3 == 0:
        return f"{listed} already {verb} the specification and should remain unchanged."
    if style_idx % 3 == 1:
        return f"Checking {listed} confirms their logic adheres to the contract without edits."
    return f"{listed} {verb} the contract invariants, so no changes are needed there."


def synthesize_deductive_trace(item: dict[str, Any], style_idx: int) -> str:
    """Method-order plain-English deductive reasoning (~350-850 BPE tok), zero diff-arrows, zero forced slots."""
    style = STYLES[style_idx % len(STYLES)]
    spec_path, clauses, consts = _spec_info(item)
    gfiles = _extract_gold_files(item["gold_content"])
    tb_lines = [ln.strip() for ln in item["smoke_traceback"].splitlines() if ln.strip()]
    fail_line = _clean_prose(tb_lines[-1][:180]) if tb_lines else "smoke test assertion failed"
    tb_low = item["smoke_traceback"].lower()
    ed_files = list(item["editable_files"])

    c_str = "; ".join(consts) if consts else "the configured constants"
    cl_str = " ".join(clauses[:4]) if clauses else "the documented specification"

    lines: list[str] = []
    if style == "method_walkthrough":
        lines.append(f"The smoke test fails with `{fail_line}` under the active settings in `{spec_path}` ({c_str}).")
        lines.append(f"Contract requirements from `{spec_path}`: {cl_str}")
        lines.append(f"Walking through the editable code in `{', '.join(ed_files)}` in source order to see which methods actually break the contract and which are already sound:")
    elif style == "contract_audit":
        lines.append(f"Active parameters in `{spec_path}` are {c_str}, and the smoke run stops on `{fail_line}`.")
        lines.append(f"Key invariants to enforce: {cl_str}")
        lines.append(f"Auditing every function in `{', '.join(ed_files)}` in order against these rules:")
    elif style == "diagnostic_pass":
        lines.append(f"Start from the failing smoke assertion `{fail_line}` while keeping the full `{spec_path}` contract ({c_str}) in view: {cl_str}")
        lines.append(f"Reviewing `{', '.join(ed_files)}` method by method so only real contract violations are changed:")
    else:
        lines.append(f"Inspecting `{', '.join(ed_files)}` against `{spec_path}` ({c_str}) after observing `{fail_line}`.")
        lines.append(f"Required behavior: {cl_str}")

    import_notes: list[str] = []
    for ef in ed_files:
        bug_src = item["repo_files"][ef]
        gold_src = gfiles[ef]
        ordered, mod_diffs = _method_diffs(bug_src, gold_src)
        imps = _file_imports(gold_src)
        if imps:
            import_notes.append(f"`{ef}` keeps imports {', '.join(imps[:4])}")

        if len(ed_files) > 1:
            lines.append(f"In `{ef}`:")
        if mod_diffs:
            lines.append(_describe_diff_prose(f"{ef} module setup", mod_diffs, False, style_idx))

        clean_buf: list[str] = []
        for idx, (mname, hunks) in enumerate(ordered):
            if not hunks:
                clean_buf.append(mname)
                continue
            if clean_buf:
                lines.append(_summarize_clean_run(clean_buf, style_idx + idx))
                clean_buf = []
            short_fn = mname.split(".")[-1].lower()
            is_smoke = short_fn in tb_low
            lines.append(_describe_diff_prose(mname, hunks, is_smoke, style_idx + idx))
        if clean_buf:
            lines.append(_summarize_clean_run(clean_buf, style_idx + len(ordered)))

    imp_summary = "; ".join(import_notes) if import_notes else "all existing imports stay intact"
    lines.append(
        f"Final check: {imp_summary}; all method signatures (including `self` parameters) and clean helpers remain preserved, with no disallowed imports or broad exception handlers. Ready to emit the complete updated `# FILE:` block(s)."
    )
    out = "\n".join(lines)
    # Hard defensive check against accidental arrow leakage
    if "->" in out:
        out = out.replace("->", " yields ")
    return out


def build_v2_jsonl(splits_root: Path, canary_items_path: Path, out_jsonl: Path) -> dict[str, Any]:
    train_items_path = splits_root / "train_sft1" / "items.jsonl"
    items = [json.loads(ln) for ln in train_items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(items) == 360, f"Expected 360 frozen train_sft1 items, got {len(items)}"

    # Gather all strict internal bug slugs across every split to verify zero slug leakage
    all_slugs: set[str] = set()
    for p in (
        canary_items_path,
        splits_root / "dev_seen" / "items.jsonl",
        splits_root / "fresh_seen" / "items.jsonl",
        splits_root / "fresh_unseen" / "items.jsonl",
        splits_root / "bon_prompts" / "items.jsonl",
        train_items_path,
    ):
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            it = json.loads(ln)
            vs = it.get("variant_sig", "")
            for sl in vs.split(":")[-1].split("+"):
                if sl:
                    all_slugs.add(sl)
    src_corpus = "\n".join(v for it in items[:36] for v in it["repo_files"].values())
    strict_slugs = sorted(s for s in all_slugs if s not in src_corpus)

    rows: list[str] = []
    style_counts: Counter[str] = Counter()
    for i, it in enumerate(items):
        rc = synthesize_deductive_trace(it, i)
        assert rc.strip(), f"Empty trace for {it['item_id']}"
        assert not find_banned_prompt_substrings(rc), f"Banned substring in {it['item_id']}"
        for fp in FORBIDDEN_TRACE_PHRASES:
            assert fp not in rc, f"Forbidden phrase {fp!r} in {it['item_id']}"
        leaked = [sl for sl in strict_slugs if sl in rc]
        assert not leaked, f"Internal slug leaked in {it['item_id']}: {leaked}"
        style = STYLES[i % len(STYLES)]
        style_counts[style] += 1
        rows.append(
            json.dumps(
                {
                    "item_id": it["item_id"],
                    "band": it["band"],
                    "domain": it["domain"],
                    "trace_style": style,
                    "messages": [
                        {"role": "user", "content": it["prompt"]},
                        {"role": "assistant", "reasoning_content": rc, "content": it["gold_content"]},
                    ],
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    raw = "".join(rows).encode("utf-8")
    assert b"\r" not in raw
    out_jsonl.write_bytes(raw)
    audit = {
        "rows": len(rows),
        "source_items_sha256": hashlib.sha256(train_items_path.read_bytes()).hexdigest(),
        "sft_train_v2_sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
        "style_counts": dict(style_counts),
        "strict_slugs_checked": len(strict_slugs),
        "slug_leaks": 0,
        "forbidden_phrase_leaks": 0,
    }
    (out_jsonl.parent / "sft_train_v2_audit.json").write_bytes((json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-root", type=Path, required=True)
    ap.add_argument("--canary-items", type=Path, required=True)
    ap.add_argument("--out-jsonl", type=Path, required=True)
    args = ap.parse_args(argv)
    print(json.dumps(build_v2_jsonl(args.splits_root, args.canary_items, args.out_jsonl), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
