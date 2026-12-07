"""Disjoint Stage-1..4 dataset builder & concise zero-slug trace synthesizer for nemotron_code_patch_v3 ($0, stdlib)."""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from code_patch_verifier import find_banned_prompt_substrings, format_patch_blocks, verify_completion
from generate_code_patch_data import (
    BANDS,
    BUILDERS,
    TRAIN_FAMILIES,
    UNSEEN_EVAL_FAMILIES,
    _compact_py,
    generate_item,
)

STYLES = (
    "traceback_clause_audit",
    "method_checklist",
    "root_cause_triage",
    "invariant_check",
    "compact_audit",
)
CONST_RE = re.compile(r"^([A-Z][A-Z0-9_]+(?:,\s*[A-Z][A-Z0-9_]+)*)\s*=\s*(.+)$")


def pkg_mode_key(variant_sig: str) -> str:
    return ":".join(variant_sig.split(":")[:-1])


def bug_slugs(variant_sig: str) -> list[str]:
    return [s for s in variant_sig.split(":")[-1].split("+") if s]


def _spec_gold_sha(spec: dict[str, Any]) -> str:
    gold_files = {p: _compact_py(t, keep_contract=False) for p, t in spec["gold_files"].items()}
    gc = format_patch_blocks(gold_files)
    return hashlib.sha256(gc.encode("utf-8")).hexdigest()[:16]


def _enclosing_map(src: str) -> dict[int, str]:
    res: dict[int, str] = {}

    def walk(node: ast.AST, prefix: str = "") -> None:
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, ast.ClassDef):
                for ln in range(ch.lineno, getattr(ch, "end_lineno", ch.lineno) + 1):
                    res.setdefault(ln, ch.name)
                walk(ch, f"{prefix}{ch.name}.")
            elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nm = f"{prefix}{ch.name}"
                for ln in range(ch.lineno, getattr(ch, "end_lineno", ch.lineno) + 1):
                    res[ln] = nm
                walk(ch, nm + ".")

    walk(ast.parse(src))
    return res


def _all_methods(src: str) -> list[str]:
    out: list[str] = []
    for n in ast.parse(src).body:
        if isinstance(n, ast.ClassDef):
            out.extend(f"{n.name}.{m.name}" for m in n.body if isinstance(m, ast.FunctionDef))
        elif isinstance(n, ast.FunctionDef):
            out.append(n.name)
    return out


def _spec_info(it: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    ed = set(it["editable_files"])
    for path, src in sorted(it["repo_files"].items()):
        if path in ed or path.endswith("__init__.py"):
            continue
        doc = ast.get_docstring(ast.parse(src)) or ""
        if doc:
            clauses = [ln.strip() for ln in doc.splitlines() if ln.strip()]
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


def _diff_hunks(bug_src: str, gold_src: str) -> list[dict[str, str]]:
    bl, gl = bug_src.splitlines(), gold_src.splitlines()
    emap = _enclosing_map(bug_src)
    hunks: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, bl, gl).get_opcodes():
        if tag == "equal":
            continue
        ln = min(max(i1 + 1, 1), max(1, len(bl)))
        old_s = " ; ".join(x.strip() for x in bl[i1:i2] if x.strip())[:160]
        new_s = " ; ".join(x.strip() for x in gl[j1:j2] if x.strip())[:160]
        hunks.append({
            "scope": emap.get(ln, "module"),
            "old": old_s or "<missing>",
            "new": new_s or "<removed>",
        })
    return hunks


def synthesize_trace(item: dict[str, Any], style_idx: int) -> str:
    """Synthesize a concise, code-grounded, zero-slug-leakage engineering trace (~220-450 tok)."""
    style = STYLES[style_idx % len(STYLES)]
    spec_path, clauses, consts = _spec_info(item)
    gfiles = _extract_gold_files(item["gold_content"])
    tb_lines = [ln.strip() for ln in item["smoke_traceback"].splitlines() if ln.strip()]
    fail_line = tb_lines[-1][:180] if tb_lines else "smoke test assertion failed"
    ed_files = list(item["editable_files"])

    all_hunks: list[tuple[str, dict[str, str]]] = []
    clean_by_file: dict[str, list[str]] = {}
    for ef in ed_files:
        hs = _diff_hunks(item["repo_files"][ef], gfiles[ef])
        for h in hs:
            all_hunks.append((ef, h))
        buggy_scopes = {h["scope"] for h in hs}
        clean_by_file[ef] = [m for m in _all_methods(item["repo_files"][ef]) if m not in buggy_scopes][:5]

    smoke_hits: list[tuple[str, dict[str, str]]] = []
    hidden_hits: list[tuple[str, dict[str, str]]] = []
    tb_low = item["smoke_traceback"].lower()
    for idx, (ef, h) in enumerate(all_hunks):
        short_fn = h["scope"].split(".")[-1].lower()
        if idx == 0 or (short_fn != "module" and short_fn in tb_low):
            smoke_hits.append((ef, h))
        else:
            hidden_hits.append((ef, h))
    if not hidden_hits and len(smoke_hits) > 1:
        hidden_hits = smoke_hits[1:]
        smoke_hits = smoke_hits[:1]

    c_str = "; ".join(consts) if consts else "see spec constants"
    cl_str = " | ".join(clauses[:4]) if clauses else "follow spec contract"
    clean_str = (
        "; ".join(f"{ef}: {', '.join(ms)}" for ef, ms in clean_by_file.items() if ms)
        or "remaining helpers already conform"
    )

    def fmt_fix(ef: str, h: dict[str, str]) -> str:
        return f"`{ef}` `{h['scope']}`: change `{h['old']}` -> `{h['new']}`"

    if style == "traceback_clause_audit":
        lines = [
            f"Failing smoke assertion: `{fail_line}`.",
            f"Editable target(s): `{', '.join(ed_files)}`; contract in `{spec_path}` with active config ({c_str}).",
            f"Full contract clauses to audit (never stop at just the smoke test): {cl_str}.",
            "1. Smoke-path defect(s): " + "; ".join(fmt_fix(ef, h) for ef, h in smoke_hits) + ".",
            "2. Hidden contract defect(s) outside the smoke test: "
            + ("; ".join(fmt_fix(ef, h) for ef, h in hidden_hits) if hidden_hits else "none")
            + ".",
            f"3. Checked remaining methods ({clean_str}); all match the contract with no disallowed imports or broad except.",
            f"Emitting complete updated file(s) for `{', '.join(ed_files)}` directly without drafting full code in thought.",
        ]
    elif style == "method_checklist":
        lines = [
            f"Method-by-method audit of `{', '.join(ed_files)}` against `{spec_path}` ({c_str}).",
            f"Observed smoke traceback: `{fail_line}`.",
            f"Contract checklist: {cl_str}.",
            "Defective methods identified across smoke and hidden clauses:",
            *[f"- {fmt_fix(ef, h)}." for ef, h in all_hunks],
            f"Verified clean methods: {clean_str}.",
            "Every contract clause and edge condition is covered; keep scope strictly inside editable files and output `# FILE:` block(s).",
        ]
    elif style == "root_cause_triage":
        lines = [
            f"Triage `{item['item_id']}`: smoke test fails with `{fail_line}` under `{spec_path}` ({c_str}).",
            f"Contract summary: {cl_str}.",
            "Root cause A (triggered by smoke test): " + "; ".join(fmt_fix(ef, h) for ef, h in smoke_hits) + ".",
            "Root cause B (hidden contract violations not exercised by smoke test): "
            + ("; ".join(fmt_fix(ef, h) for ef, h in hidden_hits) if hidden_hits else "none")
            + ".",
            f"Verified untouched methods ({clean_str}) already satisfy invariants; no unrequested API changes or unsafe calls.",
            f"Applying only these targeted repairs to `{', '.join(ed_files)}` and outputting the complete file(s).",
        ]
    elif style == "invariant_check":
        lines = [
            f"Active parameters from `{spec_path}`: {c_str}.",
            f"Required invariants: {cl_str}.",
            f"Smoke error to explain first: `{fail_line}`.",
            "Checking every editable function against both the smoke symptom and all hidden clauses:",
            *[f"* {fmt_fix(ef, h)}." for ef, h in all_hunks],
            f"Unaffected helpers ({clean_str}) confirmed compliant; no banned imports or broad exception swallowing.",
            f"Ready to emit complete patched Python file(s) for `{', '.join(ed_files)}`.",
        ]
    else:
        lines = [
            f"Concise repair plan for `{', '.join(ed_files)}` per `{spec_path}` ({c_str}); smoke error: `{fail_line}`.",
            f"Contract rules: {cl_str}.",
            "Exact minimal edits (covering both smoke failure and hidden contract invariants):",
            *[f"- {fmt_fix(ef, h)}." for ef, h in all_hunks],
            f"Sanity check: `{clean_str}` match spec; zero extra files edited, zero disallowed stdlib/dynamic calls.",
            "Outputting the final `# FILE:` block(s) now.",
        ]
    return "\n".join(lines)


def _write_split(
    out_dir: Path,
    suite: str,
    seed: int,
    items: list[dict[str, Any]],
    fams: list[str],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in items).encode("utf-8")
    (out_dir / "items.jsonl").write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    manifest = {
        "suite": suite,
        "task": "nemotron_code_patch_v3",
        "seed": seed,
        "families": fams,
        "count": len(items),
        "unique_gold_content_hashes": len({it["gold_content_sha256"] for it in items}),
        "unique_variant_sigs": len({it["variant_sig"] for it in items}),
        "unique_pkg_modes": len({f"{it['domain']}:{pkg_mode_key(it['variant_sig'])}" for it in items}),
        "band_counts": dict(Counter(it["band"] for it in items)),
        "domain_counts": dict(Counter(it["domain"] for it in items)),
        "max_est_prompt_tokens": max(it["est_prompt_tokens"] for it in items),
        "dataset_sha256": sha,
        "files": {"items.jsonl": sha},
    }
    (out_dir / "MANIFEST.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return manifest


def _sample_filtered_fast(
    suite: str,
    seed: int,
    plan: dict[str, list[str]],
    allowed_pm: dict[str, set[str]] | None,
    ban_gold: set[str],
    ban_vsig: set[str],
    verify_per_bug: bool,
    max_workers: int = 12,
) -> list[dict[str, Any]]:
    """Pre-filter purely in-memory via BUILDERS (<0.1ms/candidate), then run full subprocess verification in parallel ONLY on accepted items."""
    used_vsig = set(ban_vsig)
    cursor: dict[tuple[str, str], int] = defaultdict(int)
    gold_sha_cache: dict[tuple[str, str, str], str] = {}
    chosen_specs: list[tuple[str, str, int]] = []

    for band in BANDS:
        for fam in plan[band]:
            found = None
            for _ in range(5000):
                idx = cursor[(band, fam)]
                cursor[(band, fam)] += 1
                rng = random.Random(f"{seed}:{suite}:{band}:{fam}:{idx}")
                spec = BUILDERS[fam](band, idx, rng)
                pm = pkg_mode_key(spec["variant_sig"])
                if allowed_pm is not None and pm not in allowed_pm[fam]:
                    continue
                vs = f"{fam}:{spec['variant_sig']}"
                if vs in used_vsig:
                    continue
                ck = (band, fam, pm)
                gsha = gold_sha_cache.get(ck)
                if gsha is None:
                    gsha = _spec_gold_sha(spec)
                    gold_sha_cache[ck] = gsha
                if gsha in ban_gold:
                    continue
                used_vsig.add(vs)
                found = (band, fam, idx)
                break
            if found is None:
                raise RuntimeError(f"Exhausted in-memory candidates for {suite} {band} {fam}")
            chosen_specs.append(found)

    print(f"  [{suite}] selected {len(chosen_specs)} candidates in-memory; running isolated verify (verify_per_bug={verify_per_bug})...", flush=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        accepted = list(
            pool.map(lambda a: generate_item(suite, a[0], a[1], a[2], seed, verify_per_bug=verify_per_bug), chosen_specs)
        )

    for idx, it in enumerate(accepted):
        old_id = it["item_id"]
        new_id = f"{suite}-{it['band'].lower()}-{it['domain']}-{idx:04d}"
        it["item_id"] = new_id
        it["prompt"] = it["prompt"].replace(f"Task `{old_id}`", f"Task `{new_id}`", 1)
    return accepted


def build_all_splits(out_root: Path, canary_items_path: Path, verify_per_bug: bool = True) -> dict[str, Any]:
    canary_items = [json.loads(ln) for ln in canary_items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    canary_gold = {it["gold_content_sha256"] for it in canary_items}
    canary_vsig = {f"{it['domain']}:{it['variant_sig']}" for it in canary_items}
    canary_pm: dict[str, set[str]] = defaultdict(set)
    for it in canary_items:
        canary_pm[it["domain"]].add(pkg_mode_key(it["variant_sig"]))

    # Fast in-memory discovery of all (pkg, mode) combos per family (<0.1s total)
    eval_pm: dict[str, set[str]] = {}
    train_pm: dict[str, set[str]] = {}
    for fam in TRAIN_FAMILIES:
        all_c = sorted({
            pkg_mode_key(BUILDERS[fam]("B1", i, random.Random(f"12345:scan:B1:{fam}:{i}"))["variant_sig"])
            for i in range(600)
        })
        ev = set(canary_pm[fam])
        target_ev = max(len(ev), len(all_c) // 3)
        for c in all_c:
            if len(ev) >= target_ev:
                break
            ev.add(c)
        tr = set(all_c) - ev
        assert ev and tr and not (ev & tr), f"Invalid partition for {fam}: ev={len(ev)} tr={len(tr)}"
        eval_pm[fam], train_pm[fam] = ev, tr

    # 1. Held-out eval splits first (so eval_gold_hashes is locked before sampling train!)
    dev_plan = {b: [f for f in TRAIN_FAMILIES for _ in range(2)] for b in BANDS}           # 36
    fresh_plan = {b: [f for f in TRAIN_FAMILIES for _ in range(4)] for b in BANDS}         # 72
    unseen_plan = {b: [f for f in UNSEEN_EVAL_FAMILIES for _ in range(4)] for b in BANDS}  # 36

    dev_items = _sample_filtered_fast("dev_seen", 2101, dev_plan, eval_pm, set(), canary_vsig, verify_per_bug)
    dev_vsig = canary_vsig | {f"{it['domain']}:{it['variant_sig']}" for it in dev_items}
    fresh_items = _sample_filtered_fast("fresh_seen", 2201, fresh_plan, eval_pm, set(), dev_vsig, verify_per_bug)
    unseen_items = _sample_filtered_fast("fresh_unseen", 2301, unseen_plan, None, set(), set(), verify_per_bug)

    eval_gold = canary_gold | {it["gold_content_sha256"] for it in dev_items + fresh_items + unseen_items}
    eval_pm_used = {f"{it['domain']}:{pkg_mode_key(it['variant_sig'])}" for it in canary_items + dev_items + fresh_items}

    # 2. Train splits (360 train_sft1 + 240 bon_prompts, strictly disjoint from all eval sets)
    sft_plan = {b: [f for f in TRAIN_FAMILIES for _ in range(20)] for b in BANDS}          # 360 (120/band, 60/fam)
    bon_plan = {                                                                            # 240 (80/band, 40/fam)
        "B1": [f for i, f in enumerate(TRAIN_FAMILIES) for _ in range(14 if i in (0, 1) else 13)],
        "B2": [f for i, f in enumerate(TRAIN_FAMILIES) for _ in range(14 if i in (2, 3) else 13)],
        "B3": [f for i, f in enumerate(TRAIN_FAMILIES) for _ in range(14 if i in (4, 5) else 13)],
    }
    sft_items = _sample_filtered_fast("train_sft1", 3101, sft_plan, train_pm, eval_gold, set(), verify_per_bug)
    sft_vsig = {f"{it['domain']}:{it['variant_sig']}" for it in sft_items}
    bon_items = _sample_filtered_fast("bon_prompts", 3201, bon_plan, train_pm, eval_gold, sft_vsig, False)

    # 3. Synthesize varied concise zero-slug traces for train_sft1 and assert zero leakage
    all_slugs = {
        sl
        for it in canary_items + dev_items + fresh_items + unseen_items + sft_items + bon_items
        for sl in bug_slugs(it["variant_sig"])
    }
    src_corpus = "\n".join(v for it in sft_items[:36] for v in it["repo_files"].values())
    strict_slugs = sorted(s for s in all_slugs if s not in src_corpus)

    sft_rows: list[str] = []
    style_counts: Counter[str] = Counter()
    for i, it in enumerate(sft_items):
        rc = synthesize_trace(it, i)
        assert rc.strip(), f"Empty reasoning for {it['item_id']}"
        assert not find_banned_prompt_substrings(rc), f"Banned tag in trace {it['item_id']}"
        leaked = [sl for sl in strict_slugs if sl in rc]
        assert not leaked, f"Internal bug slug leaked in {it['item_id']}: {leaked}"
        it["gold_reasoning"] = rc
        it["trace_style"] = STYLES[i % len(STYLES)]
        style_counts[it["trace_style"]] += 1
        sft_rows.append(
            json.dumps(
                {
                    "item_id": it["item_id"],
                    "band": it["band"],
                    "domain": it["domain"],
                    "trace_style": it["trace_style"],
                    "messages": [
                        {"role": "user", "content": it["prompt"]},
                        {"role": "assistant", "reasoning_content": rc, "content": it["gold_content"]},
                    ],
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    # 4. Hard zero-overlap assertions across every eval split
    train_gold = {it["gold_content_sha256"] for it in sft_items + bon_items}
    train_pm_used = {f"{it['domain']}:{pkg_mode_key(it['variant_sig'])}" for it in sft_items + bon_items}
    unseen_in_train = {it["domain"] for it in sft_items + bon_items} & set(UNSEEN_EVAL_FAMILIES)
    assert not (train_gold & eval_gold), f"GOLD HASH OVERLAP: {train_gold & eval_gold}"
    assert not (train_pm_used & eval_pm_used), f"PKG_MODE OVERLAP: {train_pm_used & eval_pm_used}"
    assert not unseen_in_train, f"UNSEEN FAMILY IN TRAIN: {unseen_in_train}"

    m_sft = _write_split(out_root / "train_sft1", "train_sft1", 3101, sft_items, list(TRAIN_FAMILIES))
    sft_bytes = "".join(sft_rows).encode("utf-8")
    (out_root / "train_sft1" / "sft_train.jsonl").write_bytes(sft_bytes)
    m_sft["sft_train_jsonl_sha256"] = hashlib.sha256(sft_bytes).hexdigest()
    (out_root / "train_sft1" / "MANIFEST.json").write_bytes((json.dumps(m_sft, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    m_bon = _write_split(out_root / "bon_prompts", "bon_prompts", 3201, bon_items, list(TRAIN_FAMILIES))
    m_dev = _write_split(out_root / "dev_seen", "dev_seen", 2101, dev_items, list(TRAIN_FAMILIES))
    m_frs = _write_split(out_root / "fresh_seen", "fresh_seen", 2201, fresh_items, list(TRAIN_FAMILIES))
    m_uns = _write_split(out_root / "fresh_unseen", "fresh_unseen", 2301, unseen_items, list(UNSEEN_EVAL_FAMILIES))

    audit = {
        "counts": {
            "train_sft1": len(sft_items),
            "bon_prompts": len(bon_items),
            "dev_seen": len(dev_items),
            "fresh_seen": len(fresh_items),
            "fresh_unseen": len(unseen_items),
        },
        "train_gold_hashes": len(train_gold),
        "eval_gold_hashes": len(eval_gold),
        "gold_overlap_count": len(train_gold & eval_gold),
        "pkg_mode_overlap_count": len(train_pm_used & eval_pm_used),
        "unseen_in_train_count": len(unseen_in_train),
        "strict_slugs_checked": len(strict_slugs),
        "slug_leaks": 0,
        "trace_style_counts": dict(style_counts),
        "verify_per_bug": verify_per_bug,
        "eval_pm_counts_by_family": {f: len(eval_pm[f]) for f in TRAIN_FAMILIES},
        "train_pm_counts_by_family": {f: len(train_pm[f]) for f in TRAIN_FAMILIES},
        "manifests": {
            "train_sft1": m_sft,
            "bon_prompts": m_bon,
            "dev_seen": m_dev,
            "fresh_seen": m_frs,
            "fresh_unseen": m_uns,
        },
    }
    (out_root / "split_audit.json").write_bytes((json.dumps(audit, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build disjoint Stage-1..4 splits for nemotron_code_patch_v3.")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--canary-items", type=Path, required=True)
    ap.add_argument("--no-verify-per-bug", action="store_true")
    args = ap.parse_args(argv)
    aud = build_all_splits(args.out_root, args.canary_items, verify_per_bug=not args.no_verify_per_bug)
    print(json.dumps(aud, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
