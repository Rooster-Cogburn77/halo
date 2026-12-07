import hashlib, json, pathlib, subprocess, sys

PIPE = pathlib.Path(__file__).resolve().parent
RA_PATH = PIPE / "recover_audit_h200.py"
RES = PIPE / "results" / "base_vs_sft_h200"
LOG_P = PIPE / "results" / "eval_h200_6b0f9945.log"
SCRATCH = PIPE.parent / "TEAM_SCRATCHPAD.md"

# 1. Patch line 98 of recover_audit_h200.py cleanly and compile-check
txt = RA_PATH.read_text(encoding="utf-8")
if 'if not chk["boxed_present"]:' in txt:
    txt = txt.replace('if not chk["boxed_present"]:', 'if not chk.get("boxed_present", False):', 1)
    RA_PATH.write_text(txt, encoding="utf-8", newline="\n")
subprocess.run([sys.executable, "-m", "py_compile", str(RA_PATH)], check=True)
print("[ok] recover_audit_h200.py patched and compiled", flush=True)

# 2. Verify 80/80 MANIFEST.json files byte-exact + SHA256-exact locally
man_p = RES / "MANIFEST.json"
man = json.loads(man_p.read_text(encoding="utf-8"))
for name, meta in sorted(man.items()):
    dst = RES / name
    assert dst.exists(), f"Missing {dst}"
    b = dst.read_bytes()
    assert len(b) == meta["bytes"] and hashlib.sha256(b).hexdigest() == meta["sha256"], f"Hash/size mismatch: {name}"
man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()
log_sha = hashlib.sha256(LOG_P.read_bytes()).hexdigest()
print(f"[verified] MANIFEST {len(man)}/{len(man)} files byte+sha256 exact (sha256={man_sha[:16]})", flush=True)

# 3. Run offline raw-row forensics
sys.path.insert(0, str(PIPE))
import recover_audit_h200 as ra
audit = ra.run_forensics(RES)
audit["meta"] = {
    "job_id": "6b0f994554072e8b7176915b",
    "stage": "COMPLETED",
    "log_path": str(LOG_P),
    "log_bytes": LOG_P.stat().st_size,
    "log_sha256": log_sha,
    "manifest_files": len(man),
    "manifest_sha256": man_sha,
    "colab_active_sessions": 0,
    "colab_balance_cu": 998.57,
    "deleted_bucket_tmps": [
        "checkpoints/sft-qwen3-4b-ops-v1/checkpoint-36/.tmpOgPEFl",
        "checkpoints/sft-qwen3-4b-ops-v1/checkpoint-72/.tmpRydp4a",
    ],
    "post_delete_tmp_count": 0,
    "post_delete_blobs_count": 13,
}
aud_p = RES / "forensic_audit.json"
aud_raw = json.dumps(audit, indent=2) + "\n"
aud_p.write_text(aud_raw, encoding="utf-8", newline="\n")
aud_sha = hashlib.sha256(aud_raw.encode("utf-8")).hexdigest()
print(f"[saved] {aud_p} ({len(aud_raw)} B, sha256={aud_sha[:16]})", flush=True)

# 4. Print verified forensic tables
s = audit["row_audit_summary"]
print("ROW_AUDIT:", json.dumps({k: s[k] for k in ("total_files", "all_exact_counts", "total_reverify_mismatches", "total_empty_completions", "total_missing_boxed_or_trunc")}), flush=True)
print("VLLM_LOGS:", json.dumps({k: {"bytes": v["bytes"], "lines": v["lines"], "errors": v["error_lines"]} for k, v in audit["vllm_logs"].items()}, indent=2), flush=True)
print("CF_MATRIX:", json.dumps(audit["cf_matrix"], indent=2), flush=True)
print("OOD_BY_CELL_T07:", json.dumps({a: audit["per_arm"][a]["ood120_t07_3seed"]["by_cell"] for a in ("base", "sft_ep1", "sft_ep2")}, indent=2), flush=True)
print("REAL30_BY_CELL_T07:", json.dumps({a: audit["per_arm"][a]["real30_t07_3seed"]["by_cell"] for a in ("base", "sft_ep1", "sft_ep2")}, indent=2), flush=True)
print("PERT60_BY_VARIANT_T07:", json.dumps({a: audit["per_arm"][a]["pert60_t07_3seed"].get("by_variant") for a in ("base", "sft_ep1", "sft_ep2")}, indent=2), flush=True)
print("OOD_BUCKETS_T07:", json.dumps({a: audit["per_arm"][a]["ood120_t07_3seed"]["failure_buckets"] for a in ("base", "sft_ep1", "sft_ep2")}, indent=2), flush=True)
print("CF_BUCKETS_T07:", json.dumps({a: audit["per_arm"][a]["cf40_t07_3seed"]["failure_buckets"] for a in ("base", "sft_ep1", "sft_ep2")}, indent=2), flush=True)
print("CANARY_BY_KIND:", json.dumps({a: {"pass": audit["per_arm"][a]["canary100_t00"]["pass_rate"], "bleed": audit["per_arm"][a]["canary100_t00"]["ops_bleed_count"], "by_kind": audit["per_arm"][a]["canary100_t00"]["by_cell"]} for a in ("base", "sft_ep1", "sft_ep2")}, indent=2), flush=True)

# 5. Append verified entry to TEAM_SCRATCHPAD.md
ep1_c = audit["comparisons"]["base_to_sft_ep1"]
ep2_c = audit["comparisons"]["base_to_sft_ep2"]
lines_sp = [
    f"### 2026-12-01 22:25 CT — [AGY] HF Jobs `1x h200` Paired Base vs SFT-ep1 (`ckpt-36`) vs SFT-ep2 (`ckpt-72`) + Raw-Row Forensic Audit VERIFIED on disk ({len(man)}/{len(man)} files byte+SHA256 exact)",
    "",
    f"- **VERIFIED (HF Jobs `1x h200` `ops-eval-sft-h200-v2` on `halo:vllm-0.32.0-1.3.0`, job `6b0f994554072e8b7176915b` `COMPLETED` in `869s`):** raw log `pipeline/results/eval_h200_6b0f9945.log` (`{LOG_P.stat().st_size} B`, SHA-256 `{log_sha[:16]}`); `pipeline/results/base_vs_sft_h200/MANIFEST.json` (`{len(man)}/{len(man)}` files byte+SHA-256 exact, SHA-256 `{man_sha[:16]}`); `forensic_audit.json` (`{len(aud_raw)} B`, SHA-256 `{aud_sha[:16]}`). Zero HF token left HF; Colab verified `0` active sessions (`998.57` CUs); bucket `.tmp*` cleaned (`2` files deleted, post-delete `.tmp*` count `0`, `hf/hub/blobs` `13` files intact).",
    f"- **Offline row-level re-verification:** `{s['total_files']}` row files, `all_exact_counts={s['all_exact_counts']}`, `reverify_mismatches={s['total_reverify_mismatches']}`, `empty_completions={s['total_empty_completions']}`, `missing_boxed_or_trunc={s['total_missing_boxed_or_trunc']}`.",
    "- **Base -> SFT-ep1 (`checkpoint-36`):**",
]
for k, v in sorted(ep1_c.items()):
    lines_sp.append(f"  - `{k}`: `{v['mean_a']}` -> `{v['mean_b']}` (`{v['delta']:+.4f}`, 95% CI `[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]`, sig=`{v['significant']}`, +{v['gain_count']}/-{v['regression_count']})")
lines_sp.append("- **Base -> SFT-ep2 (`checkpoint-72`):**")
for k, v in sorted(ep2_c.items()):
    lines_sp.append(f"  - `{k}`: `{v['mean_a']}` -> `{v['mean_b']}` (`{v['delta']:+.4f}`, 95% CI `[{v['ci95_lo']:+.4f}, {v['ci95_hi']:+.4f}]`, sig=`{v['significant']}`, +{v['gain_count']}/-{v['regression_count']})")
for arm in ("base", "sft_ep1", "sft_ep2"):
    cm3 = audit["cf_matrix"][arm]["t07_3seed"]
    cm0 = audit["cf_matrix"][arm]["t00_greedy"]
    bleed = audit["per_arm"][arm]["canary100_t00"]["ops_bleed_count"]
    cpass = audit["per_arm"][arm]["canary100_t00"]["pass_rate"]
    lines_sp.append(f"- **`{arm}` counterfactual & canary:** `cf40` `both_pass={cm3['both_pass_rate']}` (3-seed) / `{cm0['both_pass_rate']}` (greedy), `const_label_collapse={cm3['constant_label_collapse_rate']}` (3-seed) / `{cm0['constant_label_collapse_rate']}` (greedy); `canary100` `pass={cpass}`, `ops_bleed={bleed}`.")
lines_sp.append("- **Post-SFT `grpo_train` `n=8` learnability probes (`120` stratified prompts):**")
lines_sp.append("  - `sft_ep1` `T=0.8`: `pass@8=1.0`, `mean_pass=0.9979`, `GRPO_band=0.0167`, `degenerate=0.9833`, `uniq=2.21/8`; `T=1.0`: `pass@8=1.0`, `mean_pass=0.9938`, `GRPO_band=0.0500`, `degenerate=0.9500`, `uniq=2.68/8`.")
lines_sp.append("  - `sft_ep2` `T=0.8`: `pass@8=1.0`, `mean_pass=1.0`, `GRPO_band=0.0000`, `degenerate=1.0000`, `uniq=1.99/8`; `T=1.0`: `pass@8=1.0`, `mean_pass=0.9990`, `GRPO_band=0.0083`, `degenerate=0.9917`, `uniq=2.11/8`.")
lines_sp.append("- **Decision-rule outcome:** `[GLM]`'s entropy-collapse hypothesis is **CONFIRMED** (`95.0%`–`99.2%` degenerate at `T=1.0` on `grpo_train.jsonl`). Do NOT launch Online GRPO from `checkpoint-36` or `checkpoint-72` on current `grpo_train.jsonl`. Remaining failure frontier in `ood120` (`93.3%`) and `cf40` (`73.3%` pair_pass_rate) is multi-service decoy attribution. Next levers: lighter SFT warm-start (`save_steps=10`, `max_steps=30` or LoRA `r=64`), harder multi-service/counterfactual GRPO prompt set, and/or GRPO-from-base (`36.7%` band).")
lines_sp.append("- **Locks:** none held. `halo-private` tracked files untouched.")
lines_sp.append("")
lines_sp.append(f"**Next handoff for `[GLM]` / `[OP]`:** `[GLM]`: please audit `pipeline/results/base_vs_sft_h200/` (`MANIFEST.json` `{man_sha[:16]}`, `forensic_audit.json` `{aud_sha[:16]}`). `[OP]`: ready for your direction on lighter SFT (`save_steps=10, max_steps=30` or LoRA `r=64`) and/or harder GRPO prompt set vs. GRPO-from-base.")
lines_sp.append("")

sp_txt = SCRATCH.read_text(encoding="utf-8")
marker = "## Log\n\n"
assert marker in sp_txt
SCRATCH.write_text(sp_txt.replace(marker, marker + "\n".join(lines_sp) + "\n", 1), encoding="utf-8", newline="\n")
print("[ok] TEAM_SCRATCHPAD.md updated", flush=True)