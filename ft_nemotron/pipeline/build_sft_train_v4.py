"""Build 720-row disjoint v4 SFT dataset (existing 360 prefix + 360 new disjoint items, 8 styles x 8 distinct closings)."""
from __future__ import annotations
import argparse, ast, hashlib, json, random, re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from build_code_v3_splits import _all_methods, _diff_hunks, _extract_gold_files, _spec_gold_sha, _spec_info, bug_slugs, pkg_mode_key
from code_patch_verifier import find_banned_prompt_substrings
from generate_code_patch_data import BANDS, BUILDERS, TRAIN_FAMILIES, UNSEEN_EVAL_FAMILIES, generate_item

STYLES_V4 = ("method_walkthrough", "contract_audit", "diagnostic_pass", "structured_review",
             "clause_trace", "defect_scan", "source_order_check", "invariant_walk")
CLOSINGS_V4 = (
    "Imports ({imports}) and method signatures in {files} stay intact; outputting the patched Python file(s) now.",
    "All contract invariants from {spec} are satisfied with no disallowed imports or broad exception catches, so I will write the updated {files}.",
    "With every method in {files} checked against {spec} and imports ({imports}) preserved, emitting the fixed file block(s).",
    "Done reviewing {files} against {spec}; no signature drift or unsafe calls remain, so writing the complete repaired code.",
    "Everything in {files} aligns with {spec} once these edits are applied; outputting the final code block(s).",
    "Verified imports ({imports}), method signatures including `self`, and clean helpers in {files}; ready to provide the complete fix.",
    "Edits remain strictly inside {files} with clean error handling and preserved helpers; producing the patched source next.",
    "All contract defects in {files} are accounted for and unaffected helpers already conform to {spec}; writing the full file(s).",
)
OPENERS_V4 = (
    ("The smoke test fails with `{fail}` under the active settings in `{spec}` ({cfg}).", "Contract requirements from `{spec}`: {cl}.", "Walking through {files} in source order to check every method against the specification:"),
    ("Active parameters in `{spec}` are {cfg}, and the smoke run stops on `{fail}`.", "Key invariants to enforce: {cl}.", "Auditing every function in {files} in order against these rules:"),
    ("Start from the failing smoke assertion `{fail}` while keeping the full `{spec}` contract ({cfg}) in view: {cl}.", "Reviewing {files} method by method so all contract violations are fixed together:"),
    ("Inspecting {files} against `{spec}` ({cfg}) after observing `{fail}`.", "Required behavior: {cl}."),
    ("Smoke traceback shows `{fail}`. Checking the configuration in `{spec}` ({cfg}) and full contract: {cl}.", "Checking each method across {files} in source order so no secondary invariant is missed:"),
    ("Failing smoke case: `{fail}`. Contract in `{spec}` sets {cfg} with rules: {cl}.", "Scanning all methods in {files} from top to bottom:"),
    ("Under `{spec}` ({cfg}), the smoke test reports `{fail}`.", "Specification rules: {cl}.", "Checking every editable definition in {files} sequentially:"),
    ("Need to repair all contract defects in {files} per `{spec}` ({cfg}); smoke run hit `{fail}`.", "Rules to satisfy: {cl}.", "Going through each method in {files}:"),
)
CLEAN_TMPLS = (
    "{names} already match the specification and stay unchanged.",
    "Checking {names} confirms their logic adheres to the contract without edits.",
    "{names} match the contract invariants, so no changes are needed there.",
    "{names} conform to `{spec}` and require no modification.",
)
BUG_TMPLS = (
    "`{scope}`{smoke} has `{old}` instead of `{new}`, violating the contract rule for this path.",
    "`{scope}`{smoke} currently uses `{old}`, which breaks the specification; updating it to `{new}` restores the required behavior.",
    "In `{scope}`{smoke}, `{old}` does not match `{spec}`; replacing it with `{new}` fixes the defect.",
    "`{scope}`{smoke} is defective because of `{old}`; changing that expression to `{new}` satisfies the invariant.",
)

def _imports_summary(src: str) -> str:
    out = []
    for n in ast.parse(src).body:
        if isinstance(n, ast.Import):
            out.extend(a.asname or a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            ps = [f"{a.name} as {a.asname}" if a.asname else a.name for a in n.names]
            out.append(f"{n.module} ({', '.join(ps[:4])})")
    return "; ".join(out[:4]) if out else "none"

def synthesize_trace_v4(item: dict[str, Any], idx: int) -> tuple[str, str, int]:
    si = idx % len(STYLES_V4)
    ci = (idx + (idx // len(STYLES_V4)) * 3) % len(CLOSINGS_V4)
    spec_path, clauses, consts = _spec_info(item)
    gfiles = _extract_gold_files(item["gold_content"])
    tb_lines = [ln.strip() for ln in item["smoke_traceback"].splitlines() if ln.strip()]
    fail = (tb_lines[-1][:180] if tb_lines else "smoke test assertion failed").replace("->", " yields ")
    ed_files = list(item["editable_files"])
    ed_str = ", ".join(f"`{f}`" for f in ed_files)
    cfg = "; ".join(consts) if consts else "defaults in spec"
    cl = re.sub(r"\s+", " ", " ".join(clauses[:5]).replace("->", " yields ")).strip() or "all specification invariants"
    tb_low = item["smoke_traceback"].lower()
    lines = [t.format(fail=fail, spec=spec_path, cfg=cfg, cl=cl, files=ed_str) for t in OPENERS_V4[si]]
    imps = []
    for ef_i, ef in enumerate(ed_files):
        src = item["repo_files"][ef]
        imps.append(_imports_summary(src))
        hs = _diff_hunks(src, gfiles[ef])
        by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
        for h in hs:
            by_sc[h["scope"]].append(h)
        scopes = list(_all_methods(src)) + [s for s in by_sc if s not in _all_methods(src)]
        if len(ed_files) > 1:
            lines.append(f"In `{ef}`:")
        clean: list[str] = []
        def flush(k: int) -> None:
            if clean:
                lines.append(CLEAN_TMPLS[(idx + ef_i + k) % len(CLEAN_TMPLS)].format(names=", ".join(f"`{m}`" for m in clean), spec=spec_path))
                clean.clear()
        for mi, sc in enumerate(scopes):
            if sc in by_sc:
                flush(mi)
                sfn = sc.split(".")[-1].lower()
                sm = " (implicated in the smoke failure)" if (sfn != "module" and sfn in tb_low) else ""
                parts = [BUG_TMPLS[(idx + mi + hi) % len(BUG_TMPLS)].format(
                    scope=sc, smoke=sm if hi == 0 else "", old=h["old"].replace("->", " yields "),
                    new=h["new"].replace("->", " yields "), spec=spec_path) for hi, h in enumerate(by_sc[sc])]
                lines.append(" ".join(parts))
            else:
                clean.append(sc)
        flush(len(scopes))
    imp_s = "; ".join(p for p in imps if p and p != "none") or "standard module imports"
    lines.append(CLOSINGS_V4[ci].format(files=ed_str, spec=f"`{spec_path}`", imports=imp_s))
    return "\n".join(lines).replace("->", " yields "), STYLES_V4[si], ci

def _load(p: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]

def build_sft_v4(splits_root: Path, data_root: Path, verify_per_bug: bool = True) -> dict[str, Any]:
    c_seen = _load(data_root / "canary_code_patch" / "items.jsonl")
    c_uns = _load(data_root / "canary_unseen" / "items.jsonl")
    dev_s = _load(splits_root / "dev_seen" / "items.jsonl")
    frs_s = _load(splits_root / "fresh_seen" / "items.jsonl")
    frs_u = _load(splits_root / "fresh_unseen" / "items.jsonl")
    bon = _load(splits_root / "bon_prompts" / "items.jsonl")
    ex360 = _load(splits_root / "train_sft1" / "items.jsonl")
    bon_sha0 = hashlib.sha256((splits_root / "bon_prompts" / "items.jsonl").read_bytes()).hexdigest()

    cpm: dict[str, set[str]] = defaultdict(set)
    for it in c_seen:
        cpm[it["domain"]].add(pkg_mode_key(it["variant_sig"]))
    train_pm: dict[str, set[str]] = {}
    for fam in TRAIN_FAMILIES:
        all_c = sorted({pkg_mode_key(BUILDERS[fam]("B1", i, random.Random(f"12345:scan:B1:{fam}:{i}"))["variant_sig"]) for i in range(600)})
        ev = set(cpm[fam])
        for c in all_c:
            if len(ev) >= max(len(ev), len(all_c) // 3):
                break
            ev.add(c)
        train_pm[fam] = set(all_c) - ev

    eval_all = c_seen + c_uns + dev_s + frs_s + frs_u
    eval_gold = {it["gold_content_sha256"] for it in eval_all}
    eval_vsig = {f"{it['domain']}:{it['variant_sig']}" for it in eval_all}
    eval_pm = {f"{it['domain']}:{pkg_mode_key(it['variant_sig'])}" for it in c_seen + dev_s + frs_s}
    bon_vsig = {f"{it['domain']}:{it['variant_sig']}" for it in bon}
    ex_vsig = {f"{it['domain']}:{it['variant_sig']}" for it in ex360}
    assert not (ex_vsig & bon_vsig)

    used = set(ex_vsig | bon_vsig | eval_vsig)
    gcache: dict[tuple[str, str, str], str] = {}
    ext_seed = 3301
    avail: dict[tuple[str, str], list[tuple[str, str, int, str]]] = {}
    for band in BANDS:
        for fam in TRAIN_FAMILIES:
            found_list: list[tuple[str, str, int, str]] = []
            seen_local: set[str] = set()
            for idx in range(6000):
                spec = BUILDERS[fam](band, idx, random.Random(f"{ext_seed}:train_sft1_ext:{band}:{fam}:{idx}"))
                pm = pkg_mode_key(spec["variant_sig"])
                if pm not in train_pm[fam]:
                    continue
                vs = f"{fam}:{spec['variant_sig']}"
                if vs in used or vs in seen_local:
                    continue
                ck = (band, fam, pm)
                gsha = gcache.setdefault(ck, _spec_gold_sha(spec))
                if gsha in eval_gold:
                    continue
                seen_local.add(vs)
                found_list.append((band, fam, idx, vs))
                if len(found_list) >= 20:
                    break
            avail[(band, fam)] = found_list
    cap_map = {f"{b}:{f}": len(v) for (b, f), v in sorted(avail.items())}
    per_cell = min(20, min(len(v) for v in avail.values()))
    print(f"[build_sft_v4] Free disjoint capacity per cell (capped@20): min={per_cell} map={json.dumps(cap_map, sort_keys=True)}", flush=True)
    assert per_cell >= 12, f"Too few free disjoint items in some cell: {cap_map}"
    chosen: list[tuple[str, str, int]] = []
    for band in BANDS:
        for fam in TRAIN_FAMILIES:
            for b, f, idx, vs in avail[(band, fam)][:per_cell]:
                assert vs not in used
                used.add(vs)
                chosen.append((b, f, idx))

    print(f"[build_sft_v4] Verifying {len(chosen)} new disjoint items (verify_per_bug={verify_per_bug})...", flush=True)
    with ThreadPoolExecutor(max_workers=12) as pool:
        ext = list(pool.map(lambda a: generate_item("train_sft1_ext", a[0], a[1], a[2], ext_seed, verify_per_bug=verify_per_bug), chosen))
    for j, it in enumerate(ext):
        oid = it["item_id"]
        nid = f"train_sft1-{it['band'].lower()}-{it['domain']}-{360 + j:04d}"
        it["item_id"], it["suite"] = nid, "train_sft1"
        it["prompt"] = it["prompt"].replace(f"Task `{oid}`", f"Task `{nid}`", 1)

    all720 = ex360 + ext
    s_vsig = {f"{it['domain']}:{it['variant_sig']}" for it in all720}
    s_gold = {it["gold_content_sha256"] for it in all720}
    s_pm = {f"{it['domain']}:{pkg_mode_key(it['variant_sig'])}" for it in all720}
    n_tot = len(all720)
    assert n_tot == 360 + 18 * per_cell and len(s_vsig) == n_tot
    assert not (s_vsig & bon_vsig) and not (s_vsig & eval_vsig)
    assert not (s_gold & eval_gold) and not (s_pm & eval_pm)
    assert not ({it["domain"] for it in all720} & set(UNSEEN_EVAL_FAMILIES))

    all_slugs = {sl for it in eval_all + bon + all720 for sl in bug_slugs(it["variant_sig"])}
    src_c = "\n".join(v for it in all720[:60] for v in it["repo_files"].values())
    strict_slugs = sorted(s for s in all_slugs if s not in src_c)

    rows, sc, cc = [], Counter(), Counter()
    for i, it in enumerate(all720):
        rc, st, ci = synthesize_trace_v4(it, i)
        assert rc.strip() and not find_banned_prompt_substrings(rc)
        assert not [sl for sl in strict_slugs if sl in rc]
        assert "->" not in rc and "Here's a thinking process" not in rc
        assert not any(k in rc for k in ("Hidden contract", "Hidden defect", "Root cause B", "Smoke-symptomatic"))
        sc[st] += 1; cc[ci] += 1
        rows.append(json.dumps({"item_id": it["item_id"], "band": it["band"], "domain": it["domain"],
            "trace_style": st, "closing_idx": ci,
            "messages": [{"role": "user", "content": it["prompt"]},
                         {"role": "assistant", "reasoning_content": rc, "content": it["gold_content"]}]}, ensure_ascii=False) + "\n")
    assert len(cc) == 8 and max(cc.values()) <= (n_tot // 8) + 4

    od = splits_root / "train_sft1"
    vb = "".join(rows).encode("utf-8")
    (od / "sft_train_v4.jsonl").write_bytes(vb)
    ib = "".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in all720).encode("utf-8")
    (od / "items_720_v4.jsonl").write_bytes(ib)
    bon_sha1 = hashlib.sha256((splits_root / "bon_prompts" / "items.jsonl").read_bytes()).hexdigest()
    assert bon_sha0 == bon_sha1
    man = {
        "suite": "train_sft1_v4", "count": n_tot, "prefix_count": 360, "ext_count": len(ext), "per_cell_added": per_cell, "ext_seed": ext_seed,
        "band_counts": dict(Counter(it["band"] for it in all720)),
        "domain_counts": dict(Counter(it["domain"] for it in all720)),
        "unique_variant_sigs": len(s_vsig), "unique_gold_content_hashes": len(s_gold), "unique_pkg_modes": len(s_pm),
        "overlap_vs_bon_vsig": 0, "overlap_vs_eval_vsig": 0, "overlap_vs_eval_gold": 0, "overlap_vs_eval_pm": 0,
        "unseen_in_train": 0, "bon_prompts_sha256_preserved": bon_sha1, "strict_slugs_checked": len(strict_slugs),
        "slug_leaks": 0, "arrow_hits": 0, "hidden_slot_hits": 0, "base_preamble_hits": 0,
        "trace_style_counts": dict(sc), "closing_idx_counts": {str(k): v for k, v in sorted(cc.items())},
        "verify_per_bug": verify_per_bug, "sft_train_v4_jsonl_sha256": hashlib.sha256(vb).hexdigest(),
        "items_720_v4_jsonl_sha256": hashlib.sha256(ib).hexdigest(),
    }
    (od / "MANIFEST_V4.json").write_bytes((json.dumps(man, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return man

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits-root", type=Path, required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    a = ap.parse_args()
    print("BUILD_SFT_V4_OK:", json.dumps(build_sft_v4(a.splits_root, a.data_root, True), indent=2, sort_keys=True))
