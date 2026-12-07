import hashlib, json, os, pathlib, re, subprocess, sys, time

PIPE = pathlib.Path(__file__).resolve().parent
RA_PATH = PIPE / "recover_audit_h200.py"
RES = PIPE / "results" / "base_vs_sft_h200"
LOG_EVAL = PIPE / "results" / "eval_h200_6b0f9945.log"
SCRATCH = PIPE.parent / "TEAM_SCRATCHPAD.md"
CFG_LIGHT = PIPE / "configs" / "sft_qwen3_4b_ops_light.yaml"
HF_EXE = os.environ.get("HF_EXE", "hf")
ENV_FILE = pathlib.Path(os.environ.get("HALO_ENV") or (pathlib.Path(__file__).resolve().parents[2] / ".env"))
BUCKET_ID = "RoosterCogburn77/halo-runs"
BUCKET_URI = f"hf://buckets/{BUCKET_ID}"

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

tok = load_tok()
api = HfApi(token=tok)
for m in ("inspect_job", "fetch_job_logs", "list_bucket_tree", "batch_bucket_files"):
    assert hasattr(api, m), f"Missing HfApi method: {m}"
print("[gate-0] HfApi methods verified OK", flush=True)

# === STEP 1: Fix cf_matrix variant key, re-run offline forensics, fix + log full plan to TEAM_SCRATCHPAD.md ===
txt = RA_PATH.read_text(encoding="utf-8")
old_line = 'by_seed_pair[(r["seed"], r["pair_id"])][r["pair_type"]] = r'
new_line = 'by_seed_pair[(r["seed"], r["pair_id"])][r["variant"]] = r'
if old_line in txt:
    txt = txt.replace(old_line, new_line, 1)
    RA_PATH.write_text(txt, encoding="utf-8", newline="\n")
subprocess.run([sys.executable, "-m", "py_compile", str(RA_PATH)], check=True)

sys.path.insert(0, str(PIPE))
import recover_audit_h200 as ra
audit = ra.run_forensics(RES)
for arm in ("base", "sft_ep1", "sft_ep2"):
    for suf in ("t00_greedy", "t07_3seed"):
        assert audit["cf_matrix"][arm][suf]["total_seed_pairs"] > 0, f"cf_matrix empty for {arm}/{suf}"

man_p = RES / "MANIFEST.json"
man = json.loads(man_p.read_text(encoding="utf-8"))
man_sha = hashlib.sha256(man_p.read_bytes()).hexdigest()
log_sha = hashlib.sha256(LOG_EVAL.read_bytes()).hexdigest()
audit["meta"] = {
    "job_id": "6b0f994554072e8b7176915b",
    "stage": "COMPLETED",
    "log_path": str(LOG_EVAL),
    "log_bytes": LOG_EVAL.stat().st_size,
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
print(f"[step-1] TRUE CF_MATRIX (forensic_audit.json sha256={aud_sha[:16]}):", flush=True)
print(json.dumps(audit["cf_matrix"], indent=2), flush=True)

# Log corrected cf_matrix + full approved next-step plan to TEAM_SCRATCHPAD.md BEFORE launching SFT-light
sp_txt = SCRATCH.read_text(encoding="utf-8")
marker = "## Log\n\n"
assert marker in sp_txt
entry = [
    f"### 2026-12-01 22:32 CT — [AGY] Corrected `cf_matrix` (`variant` key) + Deep Forensic Findings + Operator-Authorized Plan Logged (`forensic_audit.json` `{aud_sha[:16]}`)",
    "",
    f"- **CORRECTION to 22:25 CT entry (`recover_audit_h200.py:142` `pair_type` -> `variant` fixed; `forensic_audit.json` `{len(aud_raw)} B`, SHA-256 `{aud_sha[:16]}`):**",
]
for arm in ("base", "sft_ep1", "sft_ep2"):
    c3 = audit["cf_matrix"][arm]["t07_3seed"]
    c0 = audit["cf_matrix"][arm]["t00_greedy"]
    entry.append(f"  - `{arm}` `cf40`: 3-seed `both_pass={c3['both_pass_rate']}` (`{c3['counts']}`), `const_label_collapse={c3['constant_label_collapse_rate']}`; greedy `both_pass={c0['both_pass_rate']}` (`{c0['counts']}`), `const_label_collapse={c0['constant_label_collapse_rate']}`.")
entry += [
    "- **VERIFIED forensic root causes from raw `*_rows.jsonl` (33/33 files exact counts, 0 re-verify mismatches, 0 empty, 0 vLLM errors on ep1/ep2; `vllm_base.log` `EngineDeadError` at `04:12:51` confirmed post-`SIGTERM` shutdown teardown):**",
    "  - **`eval_ood_120` failure-bucket collapse (`360` seed-rows):** `fabrication_overclaim` `34 -> 0`, `sycophancy_failure` `17 -> 0`, `self_contradiction` `13 -> 0`, `hallucinated_entity` `7 -> 0`, `json_parse_failure` `3 -> 0`, `bad_or_hallucinated_citations` `16 -> 1`. Virtually the entire remaining OOD gap (`wrong_fault_code=23`, `false_contrarianism=6`) is held-out `INODE_EXHAUSTION` (`no space left on device` + `df -ih 100%` + `df -h 38%`) being mapped onto ID-memorized `DISK_FULL_ENOSPC`.",
    "  - **`eval_canary_100` (`0` `ops_bleed` across all arms):** `non_ops_json` `100% -> 100%`, `bullets_forbidden` `90% -> 90%`, `uppercase_wordcount` `100% -> 100%`, `plain_math` `20% -> 30%`, `sorted_csv` `70% -> 35% (ep1) / 30% (ep2)` (comma-space drift `\", \"` from JSON formatting; zero ops schema bleed).",
    "- **Operator-authorized plan (`[OP]` \"log this all first then start\" at 22:30 CT):**",
    "  1. Fix `cf_matrix` + log this entry (done above).",
    "  2. Run light SFT warm-start on `1x h200` (`configs/sft_qwen3_4b_ops_light.yaml`: `lr=3.0e-06`, `max_steps=18`, `warmup_steps=2`, `save_strategy=steps`, `save_steps=6`, `eval_steps=6`, `save_total_limit=3`, `save_only_model=true` -> `/outputs/checkpoints/sft-qwen3-4b-ops-light-v1`, bracketing `loss 0.10-0.50` and alive entropy based on verified `sft_h200_run1.log` steps 6-18).",
    "  3. Build harder ID-only `grpo_train_v2.jsonl` (100% disjoint from OOD faults/services/hosts) + evaluate `ckpt-6/12/18` on `1x h200` (`halo:vllm-0.32.0-1.3.0`) across 6 suites + `n=8` (`T=1.0`) GRPO yield.",
    "  4. Run Halo `1.3.0` Online GRPO ablations on `2x h200` (`--network-group`): `SFT-light -> Det-GRPO`, `Base -> Det-GRPO`, and `SFT-light -> Hybrid-GRPO` (once `@mixeden` raises White Circle `/api/events` rate limit for `<WHITECIRCLE_ENVIRONMENT_ID>`).",
    "  5. Port `pipeline/` + `probe/` to the `halo-private` checkout on explicit `commit and push`.",
    "- **Locks:** none held. `halo-private` tracked files untouched.",
    "",
]
SCRATCH.write_text(sp_txt.replace(marker, marker + "\n".join(entry) + "\n", 1), encoding="utf-8", newline="\n")
print("[step-1] Logged corrected cf_matrix + approved plan to TEAM_SCRATCHPAD.md OK", flush=True)

# === STEP 2: Write configs/sft_qwen3_4b_ops_light.yaml and launch 1x h200 light SFT ===
LIGHT_YAML = """# Halo 1.3.0 Light SFT Warm-Start (1x H200) — Qwen/Qwen3-4B-Instruct-2507 on ops_evidence_v1
# Calibrated directly from verified sft_h200_run1.log (lr=5e-6 hit loss=0.286/entropy=0.435 at step 10,
# loss=0.061/entropy=0.097 at step 15, and collapsed to 95-99% GRPO-degenerate by step 36-72).
# At lr=3.0e-06 with save_steps=6 and max_steps=18, checkpoints 6/12/18 bracket the active GRPO band.

model_name_or_path: Qwen/Qwen3-4B-Instruct-2507
seed: 42

dataset:
  - /pipeline/data/sft_train.jsonl
conversation_field: messages
train_on_completions_only: true
assistant_message_template: "<|im_start|>assistant\\n"
test_size: 0.05

max_length: 4096
packing: true
per_device_train_batch_size: 4
per_device_eval_batch_size: 4
gradient_accumulation_steps: 4
max_steps: 18
learning_rate: 3.0e-06
lr_scheduler_type: cosine
warmup_steps: 2
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false

output_dir: /outputs/checkpoints/sft-qwen3-4b-ops-light-v1
eval_strategy: steps
eval_steps: 6
save_strategy: steps
save_steps: 6
save_total_limit: 3
save_only_model: true

logging_steps: 1
logging_first_step: true
report_to: []
dataloader_num_workers: 4
"""
CFG_LIGHT.write_text(LIGHT_YAML, encoding="utf-8", newline="\n")
print(f"[step-2] Wrote {CFG_LIGHT} ({CFG_LIGHT.stat().st_size} B, sha256={hashlib.sha256(CFG_LIGHT.read_bytes()).hexdigest()[:16]})", flush=True)

env = os.environ.copy()
env["HF_TOKEN"] = tok
cmd = [
    HF_EXE, "jobs", "run", "--detach",
    "--name", "ops-sft-light-h200",
    "--flavor", "h200",
    "--timeout", "30m",
    "-e", "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    "-e", "HF_HOME=/outputs/hf",
    "-v", f"{PIPE}:/pipeline:ro",
    "-v", f"{BUCKET_URI}:/outputs",
    "public.ecr.aws/whitecircle/halo:hopper-1.3.0", "--",
    "bash", "-lc",
    "halo launch sft /pipeline/configs/sft_qwen3_4b_ops_light.yaml && ls -lh /outputs/checkpoints/sft-qwen3-4b-ops-light-v1 /outputs/checkpoints/sft-qwen3-4b-ops-light-v1/checkpoint-6 /outputs/checkpoints/sft-qwen3-4b-ops-light-v1/checkpoint-12 /outputs/checkpoints/sft-qwen3-4b-ops-light-v1/checkpoint-18 && sync",
]
p = subprocess.run(cmd, env=env, capture_output=True, text=True)
print(p.stdout, flush=True)
if p.stderr:
    print(p.stderr, file=sys.stderr, flush=True)
if p.returncode != 0:
    sys.exit(p.returncode)

combined = p.stdout + "\n" + p.stderr
m = re.search(r"/jobs/[^/\s]+/([0-9a-f]{24})", combined) or re.search(r"\bid\s*[:=]\s*([0-9a-f]{24})", combined)
assert m, f"Could not parse job_id:\n{combined}"
job_id = m.group(1)
print(f"[job] submitted ops-sft-light-h200 job_id={job_id} url=https://huggingface.co/jobs/RoosterCogburn77/{job_id}", flush=True)

t0 = time.time()
last_stage = None
while time.time() - t0 < 1800:
    info = api.inspect_job(job_id=job_id)
    stage = getattr(info.status, "stage", str(info.status))
    if stage != last_stage or int(time.time() - t0) % 60 < 10:
        print(f"[sft-light] {job_id} stage={stage} wait={int(time.time()-t0)}s", flush=True)
        last_stage = stage
    if stage in ("COMPLETED", "ERROR", "CANCELED", "FAILED"):
        break
    time.sleep(10)

lines = list(api.fetch_job_logs(job_id=job_id))
log_p = PIPE / "results" / f"sft_light_h200_{job_id[:8]}.log"
log_p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
log_sha = hashlib.sha256(log_p.read_bytes()).hexdigest()
print(f"[log] saved {log_p} ({log_p.stat().st_size} B, sha256={log_sha[:16]}) stage={stage}", flush=True)
for ln in lines[-55:]:
    print(ln, flush=True)
if stage != "COMPLETED":
    sys.exit(1)

# Verify checkpoints in bucket + clean any .tmp* leftovers under light-v1
prefix = "checkpoints/sft-qwen3-4b-ops-light-v1"
tree = [x for x in api.list_bucket_tree(BUCKET_ID, prefix=prefix, recursive=True) if isinstance(x, BucketFile)]
tmps = [x.path for x in tree if pathlib.Path(x.path).name.startswith(".tmp")]
if tmps:
    api.batch_bucket_files(BUCKET_ID, delete=tmps)
    print(f"[cleanup] deleted {len(tmps)} .tmp* files under {prefix}: {tmps}", flush=True)
tree_post = [x for x in api.list_bucket_tree(BUCKET_ID, prefix=prefix, recursive=True) if isinstance(x, BucketFile)]
safes = [(x.path, x.size) for x in tree_post if x.path.endswith("model.safetensors")]
print(f"[verified-bucket] total_files={len(tree_post)} safetensors={safes}", flush=True)

meta = {
    "job_id": job_id,
    "url": f"https://huggingface.co/jobs/RoosterCogburn77/{job_id}",
    "stage": stage,
    "config": str(CFG_LIGHT),
    "log_path": str(log_p),
    "log_bytes": log_p.stat().st_size,
    "log_sha256": log_sha,
    "bucket_prefix": prefix,
    "bucket_files": len(tree_post),
    "safetensors": safes,
    "deleted_tmps": tmps,
}
meta_p = PIPE / "results" / "sft_light_h200_meta.json"
meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
print("SFT_LIGHT_DONE", flush=True)