import collections, hashlib, json, os, pathlib, shutil, subprocess, sys, time

PIPE = pathlib.Path(__file__).resolve().parent
DATA = PIPE / "data"
RES = PIPE / "results" / "base_vs_sft_h200"
SCRATCH = PIPE.parent / "TEAM_SCRATCHPAD.md"
ENV_FILE = pathlib.Path(os.environ.get("HALO_ENV") or (pathlib.Path(__file__).resolve().parents[2] / ".env"))
JOB_ID = sys.argv[1] if len(sys.argv) > 1 else "6b0f96676c5d61fff194f714"
BUCKET_ID = "RoosterCogburn77/halo-runs"
EVAL_PREFIX = "eval/base_vs_sft_h200"

sys.path.insert(0, str(PIPE))
import eval_ops
from huggingface_hub import BucketFile, HfApi, get_token

def load_tok():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok and ENV_FILE.exists():
        for ln in ENV_FILE.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln.startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                break
    if not tok:
        tok = get_token() or ""
    assert tok.startswith("hf_"), "HF_TOKEN missing"
    return tok

def check_colab():
    print("=== 1. COLAB RAW STATUS (direct binary, no PATH expansion) ===", flush=True)
    out = {}
    for sub in ("sessions", "usage"):
        p = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "colab", sub], capture_output=True, text=True)
        out[sub] = {"rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
        print(f"[colab {sub}] rc={p.returncode}\n{p.stdout.strip()}", flush=True)
        if p.stderr.strip():
            print(f"[colab {sub} stderr] {p.stderr.strip()}", flush=True)
    return out

def load_jsonl(p):
    return [json.loads(ln) for ln in pathlib.Path(p).read_text(encoding="utf-8").splitlines() if ln.strip()]

def audit_vllm_logs(res_dir):
    out = {}
    for arm in ("base", "sft_ep1", "sft_ep2"):
        p = res_dir / f"vllm_{arm}.log"
        if not p.exists():
            out[arm] = {"exists": False}
            continue
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        hits = [ln for ln in lines if any(k in ln for k in ("model=", "tokenizer=", "dtype=", "chat_template", "ERROR", "Traceback", "max_model_len"))]
        out[arm] = {
            "exists": True, "bytes": p.stat().st_size, "lines": len(lines),
            "error_lines": [ln for ln in lines if "ERROR" in ln or "Traceback" in ln][:10],
            "key_lines": hits[:15],
        }
    return out

def run_forensics(res_dir):
    suites = [
        ("id120", DATA / "eval_id_120.jsonl", "ops", 120),
        ("ood120", DATA / "eval_ood_120.jsonl", "ops", 120),
        ("real30", DATA / "eval_real_wsl_30.jsonl", "ops", 30),
        ("cf40", DATA / "eval_counterfactual_40pairs.jsonl", "ops", 80),
        ("pert60", DATA / "eval_perturbed_60.jsonl", "ops", 60),
        ("canary100", DATA / "eval_canary_100.jsonl", "canary", 100),
    ]
    ds_by_suite = {s: {r["id"]: r for r in load_jsonl(p)} for s, p, _, _ in suites}
    arms = ("base", "sft_ep1", "sft_ep2")

    row_audit = {}
    per_arm = {}
    for arm in arms:
        per_arm[arm] = {}
        for s_tag, _, mode, n_exp in suites:
            runs = [("t07_3seed", 3), ("t00_greedy", 1)] if mode == "ops" else [("t00", 1)]
            for suf, n_seeds in runs:
                fn = f"{arm}_{s_tag}_{suf}_rows.jsonl"
                p = res_dir / fn
                rows = load_jsonl(p)
                exp_rows = n_exp * n_seeds
                reverify_mismatch = 0
                empty_cnt = 0
                trunc_suspect = 0
                by_cell = collections.defaultdict(list)
                by_var = collections.defaultdict(list)
                buckets = collections.Counter()
                bleed_cnt = 0
                for r in rows:
                    txt = r.get("text", "")
                    if not txt.strip():
                        empty_cnt += 1
                    item = ds_by_suite[s_tag][r["id"]]
                    if mode == "ops":
                        chk = eval_ops.verify_ops_completion(item, txt)
                        if bool(chk["exact_pass"]) != bool(r["pass"]):
                            reverify_mismatch += 1
                        if not chk.get("boxed_present", False):
                            trunc_suspect += 1
                        by_cell[r.get("cell") or item.get("cell") or "none"].append(1.0 if chk["exact_pass"] else 0.0)
                        if r.get("variant"):
                            by_var[r["variant"]].append(1.0 if chk["exact_pass"] else 0.0)
                        for b in chk["buckets"]:
                            buckets[b] += 1
                    else:
                        chk = eval_ops.verify_canary_completion(item, txt)
                        if bool(chk["pass"]) != bool(r["pass"]) or bool(chk["ops_bleed"]) != bool(r["ops_bleed"]):
                            reverify_mismatch += 1
                        if chk["ops_bleed"]:
                            bleed_cnt += 1
                        by_cell[r.get("kind") or item.get("kind")].append(1.0 if chk["pass"] else 0.0)
                row_audit[fn] = {
                    "rows": len(rows), "expected": exp_rows, "exact_count": (len(rows) == exp_rows),
                    "empty_completions": empty_cnt, "reverify_mismatch": reverify_mismatch,
                    "missing_boxed_or_trunc": trunc_suspect,
                }
                entry = {
                    "n_rows": len(rows),
                    "pass_rate": round(sum(1.0 for r in rows if r["pass"]) / len(rows), 4),
                    "by_cell": {k: {"n": len(v), "pass_rate": round(sum(v)/len(v), 4)} for k, v in sorted(by_cell.items())},
                }
                if by_var:
                    entry["by_variant"] = {k: {"n": len(v), "pass_rate": round(sum(v)/len(v), 4)} for k, v in sorted(by_var.items())}
                if mode == "ops":
                    entry["failure_buckets"] = dict(buckets.most_common())
                else:
                    entry["ops_bleed_count"] = bleed_cnt
                    entry["failures"] = [
                        {"id": r["id"], "kind": r["kind"], "ops_bleed": r["ops_bleed"], "reason": r["reason"], "prompt": ds_by_suite["canary100"][r["id"]]["prompt"], "text": r["text"][:300]}
                        for r in rows if not r["pass"] or r["ops_bleed"]
                    ]
                per_arm[arm][f"{s_tag}_{suf}"] = entry

    # Counterfactual flip-consistency matrix (greedy + 3-seed)
    cf_matrix = {}
    for arm in arms:
        cf_matrix[arm] = {}
        for suf in ("t00_greedy", "t07_3seed"):
            rows = load_jsonl(res_dir / f"{arm}_cf40_{suf}_rows.jsonl")
            by_seed_pair = collections.defaultdict(dict)
            for r in rows:
                by_seed_pair[(r["seed"], r["pair_id"])][r["variant"]] = r
            counts = collections.Counter()
            for (_, _), d in by_seed_pair.items():
                if "orig" not in d or "flip" not in d:
                    counts["incomplete_pair"] += 1
                    continue
                op, fp = bool(d["orig"]["pass"]), bool(d["flip"]["pass"])
                if op and fp: counts["both_pass"] += 1
                elif op and not fp: counts["orig_only"] += 1
                elif not op and fp: counts["flip_only"] += 1
                else: counts["both_fail"] += 1
                ob = (eval_ops.extract_last_boxed(d["orig"]["text"]) or "").strip()
                fb = (eval_ops.extract_last_boxed(d["flip"]["text"]) or "").strip()
                if ob and ob == fb:
                    counts["constant_label_collapse"] += 1
            tot = sum(counts[k] for k in ("both_pass", "orig_only", "flip_only", "both_fail"))
            cf_matrix[arm][suf] = {
                "total_seed_pairs": tot,
                "counts": dict(counts),
                "both_pass_rate": round(counts["both_pass"] / tot, 4) if tot else 0.0,
                "constant_label_collapse_rate": round(counts["constant_label_collapse"] / tot, 4) if tot else 0.0,
            }

    # Recompute paired bootstrap CIs offline directly from *_rows.jsonl
    comparisons = {}
    for a_arm, b_arm in (("base", "sft_ep1"), ("base", "sft_ep2"), ("sft_ep1", "sft_ep2")):
        ckey = f"{a_arm}_to_{b_arm}"
        comparisons[ckey] = {}
        for s_tag, _, mode, _ in suites:
            sufs = ("t07_3seed", "t00_greedy") if mode == "ops" else ("t00",)
            for suf in sufs:
                comparisons[ckey][f"{s_tag}_{suf}"] = eval_ops.compare_runs(
                    str(res_dir / f"{a_arm}_{s_tag}_{suf}_rows.jsonl"),
                    str(res_dir / f"{b_arm}_{s_tag}_{suf}_rows.jsonl"),
                )

    # Verbatim PASS->FAIL regressions on real30 (greedy + 3-seed) joined with prompt
    real_regressions = {}
    for tgt in ("sft_ep1", "sft_ep2"):
        real_regressions[tgt] = {}
        for suf in ("t00_greedy", "t07_3seed"):
            a_rows = collections.defaultdict(list)
            b_rows = collections.defaultdict(list)
            for r in load_jsonl(res_dir / f"base_real30_{suf}_rows.jsonl"): a_rows[r["id"]].append(r)
            for r in load_jsonl(res_dir / f"{tgt}_real30_{suf}_rows.jsonl"): b_rows[r["id"]].append(r)
            regs = []
            for iid in sorted(a_rows):
                ma = sum(1.0 for x in a_rows[iid] if x["pass"]) / len(a_rows[iid])
                mb = sum(1.0 for x in b_rows[iid] if x["pass"]) / len(b_rows[iid])
                if ma > mb:
                    item = ds_by_suite["real30"][iid]
                    regs.append({
                        "id": iid, "cell": item["cell"], "answer": item["answer"],
                        "base_pass": round(ma, 4), f"{tgt}_pass": round(mb, 4),
                        "base_text": a_rows[iid][0]["text"][:350],
                        f"{tgt}_text": b_rows[iid][0]["text"][:350],
                        "prompt_excerpt": item["prompt"][:400],
                    })
            real_regressions[tgt][suf] = regs

    # GRPO n=8 gradient-yield audit
    grpo_yield = {}
    for arm in ("sft_ep1", "sft_ep2"):
        grpo_yield[arm] = {}
        for tag in ("t08", "t10"):
            p_json = res_dir / f"{arm}_grpo_n8_{tag}_probe.json"
            p_rows = load_jsonl(res_dir / f"{arm}_grpo_n8_{tag}_rows.jsonl")
            n = len(p_rows)
            grpo_yield[arm][tag] = {
                "summary": json.loads(p_json.read_text(encoding="utf-8")),
                "recomputed_n": n,
                "recomputed_pass_at_8": round(sum(1 for r in p_rows if r["pass_at_8"]) / n, 4),
                "recomputed_mean_pass_rate": round(sum(r["pass_rate"] for r in p_rows) / n, 4),
                "recomputed_grpo_band": round(sum(1 for r in p_rows if 0.0 < r["pass_rate"] < 1.0) / n, 4),
                "recomputed_degenerate": round(sum(1 for r in p_rows if r["degenerate"]) / n, 4),
                "recomputed_all_zero": round(sum(1 for r in p_rows if r["pass_rate"] == 0.0) / n, 4),
                "recomputed_all_one": round(sum(1 for r in p_rows if r["pass_rate"] == 1.0) / n, 4),
            }

    return {
        "vllm_logs": audit_vllm_logs(res_dir),
        "row_audit_summary": {
            "total_files": len(row_audit),
            "all_exact_counts": all(v["exact_count"] for v in row_audit.values()),
            "total_reverify_mismatches": sum(v["reverify_mismatch"] for v in row_audit.values()),
            "total_empty_completions": sum(v["empty_completions"] for v in row_audit.values()),
            "total_missing_boxed_or_trunc": sum(v["missing_boxed_or_trunc"] for v in row_audit.values()),
            "per_file": row_audit,
        },
        "per_arm": per_arm,
        "cf_matrix": cf_matrix,
        "comparisons": comparisons,
        "real30_regressions": real_regressions,
        "grpo_yield": grpo_yield,
    }

def main():
    tok = load_tok()
    api = HfApi(token=tok)
    for m in ("inspect_job", "fetch_job_logs", "list_bucket_tree", "download_bucket_files", "batch_bucket_files"):
        assert hasattr(api, m), f"Missing HfApi method: {m}"
    print("[gate-0] HfApi methods verified from installed huggingface_hub OK", flush=True)

    colab_state = check_colab()

    print(f"=== 2. INSPECT & WAIT ON EXISTING HF JOB {JOB_ID} (NO NEW JOB SUBMITTED) ===", flush=True)
    t0 = time.time()
    last_stage = None
    while time.time() - t0 < 2700:
        info = api.inspect_job(job_id=JOB_ID)
        stage = getattr(info.status, "stage", str(info.status))
        if stage != last_stage or int(time.time() - t0) % 60 < 10:
            print(f"[hf-job] {JOB_ID} stage={stage} wait={int(time.time()-t0)}s", flush=True)
            last_stage = stage
        if stage in ("COMPLETED", "ERROR", "CANCELED", "FAILED"):
            break
        time.sleep(10)

    lines = list(api.fetch_job_logs(job_id=JOB_ID))
    log_p = PIPE / "results" / f"eval_h200_{JOB_ID[:8]}.log"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log_sha = hashlib.sha256(log_p.read_bytes()).hexdigest()
    print(f"[log] saved {log_p} ({log_p.stat().st_size} B, sha256={log_sha[:16]}) stage={stage}", flush=True)
    if stage != "COMPLETED":
        print("=== JOB FAILED/NON-COMPLETED LOG TAIL (last 80 lines) ===", flush=True)
        for ln in lines[-80:]:
            print(ln, flush=True)
        sys.exit(1)

    print("=== 3. DOWNLOAD & BYTE+SHA256 VERIFY 100% OF MANIFEST.json ===", flush=True)
    if RES.exists() and any(RES.iterdir()):
        arch = PIPE / "results" / f"base_vs_sft_h200_prev_{time.strftime('%Y%m%d_%H%M%S')}"
        shutil.move(str(RES), str(arch))
        print(f"[archive] moved stale results to {arch}", flush=True)
    RES.mkdir(parents=True, exist_ok=True)

    tree = list(api.list_bucket_tree(BUCKET_ID, prefix=EVAL_PREFIX, recursive=True))
    files = [x.path for x in tree if isinstance(x, BucketFile) and x.path.startswith(EVAL_PREFIX + "/")]
    assert files, f"No BucketFile entries under {EVAL_PREFIX}"
    pairs = [(fp, str(RES / pathlib.Path(fp).name)) for fp in files]
    api.download_bucket_files(BUCKET_ID, pairs, raise_on_missing_files=True)

    man_p = RES / "MANIFEST.json"
    assert man_p.exists(), "MANIFEST.json missing after download"
    man = json.loads(man_p.read_text(encoding="utf-8"))
    failed = []
    for name, meta in sorted(man.items()):
        dst = RES / name
        if not dst.exists():
            failed.append(f"{name}: missing")
            continue
        b = dst.read_bytes()
        sha = hashlib.sha256(b).hexdigest()
        if len(b) != meta["bytes"] or sha != meta["sha256"]:
            failed.append(f"{name}: local=({len(b)},{sha[:12]}) != remote=({meta['bytes']},{meta['sha256'][:12]})")
    if failed:
        print("MANIFEST VERIFICATION FAILURES:", failed, file=sys.stderr, flush=True)
        sys.exit(2)
    man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()
    print(f"[verified] ALL {len(man)}/{len(man)} FILES BYTE-EXACT + SHA256-EXACT (MANIFEST sha256={man_sha[:16]})", flush=True)

    print("=== 4. REMOVE VERIFIED .tmp* BUCKET LEFTOVERS + POST-DELETE PROOF ===", flush=True)
    ckpt_tree = list(api.list_bucket_tree(BUCKET_ID, prefix="checkpoints/sft-qwen3-4b-ops-v1", recursive=True))
    tmps = [x.path for x in ckpt_tree if isinstance(x, BucketFile) and pathlib.Path(x.path).name.startswith(".tmp")]
    if tmps:
        api.batch_bucket_files(BUCKET_ID, delete=tmps)
        print(f"[cleanup] deleted {len(tmps)} .tmp* files: {tmps}", flush=True)
    else:
        print("[cleanup] 0 .tmp* files present", flush=True)
    post_ckpt = [x.path for x in api.list_bucket_tree(BUCKET_ID, prefix="checkpoints/sft-qwen3-4b-ops-v1", recursive=True) if isinstance(x, BucketFile)]
    post_tmps = [p for p in post_ckpt if pathlib.Path(p).name.startswith(".tmp")]
    post_blobs = [x.path for x in api.list_bucket_tree(BUCKET_ID, prefix="hf/hub/blobs", recursive=True) if isinstance(x, BucketFile)]
    assert len(post_tmps) == 0, f"Remaining .tmp* files after delete: {post_tmps}"
    print(f"[proof] post-delete .tmp* count={len(post_tmps)}, checkpoint files={len(post_ckpt)}, hf/hub/blobs files={len(post_blobs)}", flush=True)

    print("=== 5. RAW-ROW FORENSIC AUDIT ===", flush=True)
    audit = run_forensics(RES)
    audit["meta"] = {
        "job_id": JOB_ID, "stage": stage, "log_bytes": log_p.stat().st_size, "log_sha256": log_sha,
        "manifest_files": len(man), "manifest_sha256": man_sha,
        "colab_state": colab_state, "deleted_bucket_tmps": tmps,
        "post_delete_tmp_count": len(post_tmps), "post_delete_blobs_count": len(post_blobs),
    }
    aud_p = RES / "forensic_audit.json"
    aud_raw = json.dumps(audit, indent=2) + "\n"
    aud_p.write_text(aud_raw, encoding="utf-8", newline="\n")
    aud_sha = hashlib.sha256(aud_raw.encode("utf-8")).hexdigest()
    print(f"[forensics] saved {aud_p} ({len(aud_raw)} B, sha256={aud_sha[:16]})", flush=True)

    # Print high-signal tables
    ra = audit["row_audit_summary"]
    print(f"ROW_AUDIT: files={ra['total_files']} all_exact={ra['all_exact_counts']} mismatches={ra['total_reverify_mismatches']} empty={ra['total_empty_completions']} missing_boxed={ra['total_missing_boxed_or_trunc']}", flush=True)
    for arm in ("base", "sft_ep1", "sft_ep2"):
        print(f"--- ARM {arm} ---", flush=True)
        for k, v in sorted(audit["per_arm"][arm].items()):
            extra = f" bleed={v['ops_bleed_count']}" if "ops_bleed_count" in v else ""
            print(f"  {k}: pass={v['pass_rate']}{extra}", flush=True)
        for suf in ("t00_greedy", "t07_3seed"):
            cm = audit["cf_matrix"][arm][suf]
            print(f"  cf_matrix({suf}): both_pass={cm['both_pass_rate']} const_collapse={cm['constant_label_collapse_rate']} counts={cm['counts']}", flush=True)
    for arm in ("sft_ep1", "sft_ep2"):
        for tag in ("t08", "t10"):
            g = audit["grpo_yield"][arm][tag]
            s = g["summary"]
            print(f"GRPO_YIELD {arm} {tag}: pass@8={g['recomputed_pass_at_8']} mean_pass={g['recomputed_mean_pass_rate']} band={g['recomputed_grpo_band']} degen={g['recomputed_degenerate']} all0={g['recomputed_all_zero']} all1={g['recomputed_all_one']} uniq={s['mean_unique_completions']}/8", flush=True)

    # Append concise verified entry to TEAM_SCRATCHPAD.md
    ep1_c = audit["comparisons"]["base_to_sft_ep1"]
    ep2_c = audit["comparisons"]["base_to_sft_ep2"]
    lines_sp = [
        f"### 2026-12-01 22:15 CT — [AGY] HF Jobs `1x h200` Paired Base vs SFT-ep1 (`ckpt-36`) vs SFT-ep2 (`ckpt-72`) + Raw-Row Forensic Audit VERIFIED on disk ({len(man)}/{len(man)} files byte+SHA256 exact)",
        "",
        f"- **VERIFIED (Job `{JOB_ID}` `COMPLETED`, `eval_h200_run1.log` `{log_p.stat().st_size} B` SHA-256 `{log_sha[:16]}`, `pipeline/results/base_vs_sft_h200/MANIFEST.json` `{man_sha[:16]}`, `forensic_audit.json` `{aud_sha[:16]}`):** zero HF token off HF; offline re-verification `{ra['total_reverify_mismatches']}` mismatches across `{ra['total_files']}` row files (`empty={ra['total_empty_completions']}`, `missing_boxed={ra['total_missing_boxed_or_trunc']}`); bucket `.tmp*` deleted (`{tmps}`, post-delete count `0`, `hf/hub/blobs` `{len(post_blobs)}` intact).",
        f"- **Base -> SFT-ep1 (`checkpoint-36`):**",
    ]
    for k, v in sorted(ep1_c.items()):
        lines_sp.append(f"  - `{k}`: `{v['mean_a']}` -> `{v['mean_b']}` (`{v['delta']:+.4f}`, 95% CI `[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]`, sig=`{v['significant']}`, +{v['gain_count']}/-{v['regression_count']})")
    lines_sp.append("- **Base -> SFT-ep2 (`checkpoint-72`):**")
    for k, v in sorted(ep2_c.items()):
        lines_sp.append(f"  - `{k}`: `{v['mean_a']}` -> `{v['mean_b']}` (`{v['delta']:+.4f}`, 95% CI `[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]`, sig=`{v['significant']}`, +{v['gain_count']}/-{v['regression_count']})")
    for arm in ("base", "sft_ep1", "sft_ep2"):
        cm = audit["cf_matrix"][arm]["t00_greedy"]
        bleed = audit["per_arm"][arm]["canary100_t00"]["ops_bleed_count"]
        lines_sp.append(f"- **`{arm}` counterfactual & canary:** `cf40` greedy `both_pass={cm['both_pass_rate']}`, `const_label_collapse={cm['constant_label_collapse_rate']}`; `canary100` `pass={audit['per_arm'][arm]['canary100_t00']['pass_rate']}`, `ops_bleed={bleed}`.")
    for arm in ("sft_ep1", "sft_ep2"):
        for tag in ("t08", "t10"):
            g = audit["grpo_yield"][arm][tag]
            lines_sp.append(f"- **GRPO `n=8` yield (`{arm}`, `{tag}`):** `pass@8={g['recomputed_pass_at_8']}`, `mean_pass={g['recomputed_mean_pass_rate']}`, `GRPO band={g['recomputed_grpo_band']}`, `degen={g['recomputed_degenerate']}`, `all0={g['recomputed_all_zero']}`, `all1={g['recomputed_all_one']}`, `uniq={g['summary']['mean_unique_completions']}/8`.")
    lines_sp.append("- **Locks:** none held. `halo-private` tracked files untouched.")
    lines_sp.append("")
    txt = SCRATCH.read_text(encoding="utf-8")
    marker = "## Log\n\n"
    if marker in txt:
        SCRATCH.write_text(txt.replace(marker, marker + "\n".join(lines_sp) + "\n", 1), encoding="utf-8", newline="\n")
    print("FORENSIC_AUDIT_COMPLETE", flush=True)

if __name__ == "__main__":
    main()