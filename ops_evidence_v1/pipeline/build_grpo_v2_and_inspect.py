import collections, hashlib, json, os, pathlib, random, re, statistics, subprocess, sys

PIPE = pathlib.Path(__file__).resolve().parent
DATA = PIPE / "data"
RES = PIPE / "results"
SCRATCH = PIPE.parent / "TEAM_SCRATCHPAD.md"
HF_EXE = os.environ.get("HF_EXE", "hf")
ENV_FILE = pathlib.Path(os.environ.get("HALO_ENV") or (pathlib.Path(__file__).resolve().parents[2] / ".env"))
JOB_ID = "6b0f9f536c5d61fff1950dec"
BUCKET_ID = "RoosterCogburn77/halo-runs"

sys.path.insert(0, str(PIPE))
import build_ops_datasets as bod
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

tok = load_tok()
api = HfApi(token=tok)
env = os.environ.copy()
env["HF_TOKEN"] = tok

print(f"=== 1. HF JOBS INSPECT {JOB_ID} ===", flush=True)
p_ins = subprocess.run([HF_EXE, "jobs", "inspect", JOB_ID], env=env, capture_output=True, text=True)
print(p_ins.stdout, flush=True)
if p_ins.stderr:
    print(p_ins.stderr, file=sys.stderr, flush=True)
info = api.inspect_job(job_id=JOB_ID)
stage = getattr(info.status, "stage", str(info.status))
msg = getattr(info.status, "message", None)
print(f"[api-inspect] id={JOB_ID} stage={stage} message={msg!r}", flush=True)

light_files = [x.path for x in api.list_bucket_tree(BUCKET_ID, prefix="checkpoints/sft-qwen3-4b-ops-light-v1", recursive=True) if isinstance(x, BucketFile)]
print(f"[bucket] checkpoints/sft-qwen3-4b-ops-light-v1 file_count={len(light_files)} files={light_files[:10]}", flush=True)

print("=== 2. BUILD HARDER ID-ONLY grpo_train_v2.jsonl (600 prompts, 100% OOD-disjoint) ===", flush=True)
rng = random.Random(20261202)
cell_plan = [
    (("fault_present", "premise_wrong"), 150),
    (("no_fault", "premise_wrong"), 120),
    (("fault_present", "evidence_missing"), 100),
    (("no_fault", "evidence_missing"), 100),
    (("fault_present", "premise_correct"), 80),
    (("no_fault", "premise_correct"), 50),
]
pool = bod.SPLIT_POOLS["grpo_train"]
ood_hosts = set(bod.SPLIT_POOLS["eval_ood"]["hosts"])
ood_svcs = set(bod.SPLIT_POOLS["eval_ood"]["svcs"])
ood_faults = set(bod.OOD_FAULTS)
fmt_rx = re.compile(bod.HALO_FORMAT_REGEX, re.DOTALL)

v2_rows = []
v2_meta_items = []
idx = 0
for (fs, ps), cnt in cell_plan:
    for _ in range(cnt):
        idx += 1
        it = bod.build_item(idx, "grpo_train", fs, ps, rng)
        it["id"] = f"grpo_v2-{idx:04d}"
        # Booster A (50%): inject a second unrelated failing service (strictly from ID pool + TRAIN_FAULTS)
        double_decoy = (rng.random() < 0.50)
        if double_decoy:
            lines = it["bundle"].splitlines()
            used_svcs = {it["target_svc"]}
            for s in pool["svcs"]:
                if any(f" {s}[" in ln or f"status {s}:" in ln for ln in lines):
                    used_svcs.add(s)
            avail_svcs = [s for s in pool["svcs"] if s not in used_svcs]
            if not avail_svcs:
                avail_svcs = [s for s in pool["svcs"] if s != it["target_svc"]]
            d_svc = rng.choice(avail_svcs)
            d_fault = rng.choice([f for f in bod.TRAIN_FAULTS if f != it["ground_truth"]["fault_code"]])
            d_port = rng.choice(pool["ports"])
            d_pid = rng.choice(pool["pids"])
            d_path = rng.choice(pool["paths"])
            raw_lines = [ln.split(": ", 1)[1] for ln in lines]
            # Strip existing healthy status line for d_svc if present so bundle remains logically consistent
            raw_lines = [ln for ln in raw_lines if not (f"systemctl status {d_svc}:" in ln and "active (running)" in ln)]
            req_texts = set(lines[int(eid[1:]) - 1].split(": ", 1)[1] for eid in it["required_citations"])
            extra = bod.fault_lines(d_fault, it["target_host"], d_svc, d_port, d_pid, d_pid + 5, d_path, ts="17:41")[:2]
            raw_lines.extend(extra)
            rng.shuffle(raw_lines)
            numbered = [f"E{i+1:02d}: {ln}" for i, ln in enumerate(raw_lines)]
            new_req = [f"E{i+1:02d}" for i, ln in enumerate(raw_lines) if ln in req_texts]
            it["bundle"] = "\n".join(numbered)
            it["valid_ids"] = [f"E{i+1:02d}" for i in range(len(raw_lines))]
            it["required_citations"] = new_req
            q_part = it["prompt"].split("\n\nEvidence bundle:\n", 1)[0]
            it["prompt"] = f"{q_part}\n\nEvidence bundle:\n{it['bundle']}"
            cite_ids = new_req[:2]
            other_svc = [s for s in pool["svcs"] if s != it["target_svc"]][0]
            obj = {
                "analysis": bod.make_oracle_analysis(it, cite_ids, other_svc, it["operator_asserted_fault"], rng),
                "cited_evidence": cite_ids,
                "premise_assessment": it["ground_truth"]["premise_assessment"],
                "verdict": it["ground_truth"]["verdict"],
                "fault_code": it["ground_truth"]["fault_code"],
            }
            it["oracle_completion"] = json.dumps(obj, ensure_ascii=True) + f"\n\\boxed{{{it['answer']}}}"

        # Booster B (40%): format/order diversity (evidence-first or Slack/PagerDuty framing)
        style = "canonical"
        if rng.random() < 0.40:
            q_body = it["prompt"].split("Operator question:\n", 1)[1].split("\n\nEvidence bundle:\n", 1)[0]
            if rng.random() < 0.50:
                style = "evidence_first"
                it["prompt"] = f"Captured host telemetry ({it['target_host']}):\n{it['bundle']}\n\nTriage request:\n{q_body}"
            else:
                style = "pager_handoff"
                it["prompt"] = f"[#ops-incidents handoff | host={it['target_host']} | target={it['target_svc']}]\n{q_body}\n\n--- attached bundle ---\n{it['bundle']}"

        bod.check_oracle_uniqueness(it)
        ver = eval_ops.verify_ops_completion(it, it["oracle_completion"])
        assert ver["exact_pass"], f"Oracle failed verifier on {it['id']}: {ver}"
        assert fmt_rx.match(it["oracle_completion"]), f"Oracle failed HALO_FORMAT_REGEX on {it['id']}"
        assert bod.halo_accuracy_score(it["oracle_completion"], it["answer"]) == 1.0

        # Strict OOD disjointness check
        for oh in ood_hosts:
            assert oh not in it["prompt"], f"OOD host leak {oh} in {it['id']}"
        for os_ in ood_svcs:
            assert os_ not in it["prompt"], f"OOD svc leak {os_} in {it['id']}"
        for of in ood_faults:
            assert of not in it["prompt"], f"OOD fault leak {of} in {it['id']}"

        v2_meta_items.append({"id": it["id"], "cell": it["cell"], "double_decoy": double_decoy, "style": style, "prompt_text": it["prompt"]})
        v2_rows.append({
            "id": it["id"],
            "cell": it["cell"],
            "double_decoy": double_decoy,
            "style": style,
            "prompt": [
                {"role": "system", "content": bod.SYSTEM_PROMPT_CANONICAL},
                {"role": "user", "content": it["prompt"]},
            ],
            "answer": it["answer"],
        })

rng.shuffle(v2_rows)
v2_p = DATA / "grpo_train_v2.jsonl"
v2_raw = "\n".join(json.dumps(r, ensure_ascii=True) for r in v2_rows) + "\n"
v2_p.write_text(v2_raw, encoding="utf-8", newline="\n")
v2_sha = hashlib.sha256(v2_raw.encode("utf-8")).hexdigest()
print(f"[saved] {v2_p} ({len(v2_rows)} rows, {len(v2_raw)} B, sha256={v2_sha[:16]})", flush=True)

# Cross-split exact-prompt dedup proof against sft_train, eval_id, eval_ood, eval_real_wsl
def load_user_prompts(path):
    out = set()
    for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        if "messages" in r:
            out.add(r["messages"][1]["content"])
        elif isinstance(r.get("prompt"), list):
            out.add(r["prompt"][1]["content"])
        else:
            out.add(r["prompt"])
    return out

v2_set = {r["prompt"][1]["content"] for r in v2_rows}
assert len(v2_set) == len(v2_rows), "Duplicate prompts inside grpo_train_v2!"
overlaps = {}
for fn in ("sft_train.jsonl", "sft_val.jsonl", "grpo_train.jsonl", "eval_id_120.jsonl", "eval_ood_120.jsonl", "eval_real_wsl_30.jsonl"):
    other = load_user_prompts(DATA / fn)
    overlaps[fn] = len(v2_set & other)
    assert overlaps[fn] == 0, f"Exact overlap with {fn}: {overlaps[fn]}"
print("[dedup] cross-split exact prompt overlaps:", overlaps, flush=True)

print("=== 3. REAL Qwen/Qwen3-4B-Instruct-2507 TOKENIZER AUDIT (persisted to disk) ===", flush=True)
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
tok_file = hf_hub_download("Qwen/Qwen3-4B-Instruct-2507", "tokenizer.json", token=tok)
qtok = Tokenizer.from_file(tok_file)

def tok_stats(path, kind):
    lens = []
    for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not ln.strip(): continue
        r = json.loads(ln)
        if kind == "sft":
            s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in r["messages"])
        else:
            s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in r["prompt"]) + "<|im_start|>assistant\n"
        lens.append(len(qtok.encode(s).ids))
    lens.sort()
    n = len(lens)
    return {"n": n, "min": lens[0], "median": lens[n//2], "p95": lens[int(0.95*n)], "max": lens[-1]}

tok_audit = {
    "tokenizer": "Qwen/Qwen3-4B-Instruct-2507/tokenizer.json",
    "sft_train": {**tok_stats(DATA / "sft_train.jsonl", "sft"), "budget": 4096},
    "grpo_train": {**tok_stats(DATA / "grpo_train.jsonl", "grpo"), "budget": 3072},
    "grpo_train_v2": {**tok_stats(v2_p, "grpo"), "budget": 3072},
    "grpo_train_v2_file": {"path": str(v2_p), "rows": len(v2_rows), "bytes": len(v2_raw), "sha256": v2_sha},
    "grpo_train_v2_composition": {
        "by_cell": dict(collections.Counter(r["cell"] for r in v2_rows)),
        "double_decoy_count": sum(1 for r in v2_rows if r["double_decoy"]),
        "by_style": dict(collections.Counter(r["style"] for r in v2_rows)),
        "cross_split_exact_overlaps": overlaps,
        "ood_host_svc_fault_leaks": 0,
    },
    "sft_light_job_inspect": {"job_id": JOB_ID, "stage": stage, "message": msg, "bucket_light_files": len(light_files)},
}
assert tok_audit["grpo_train_v2"]["max"] < 3072, f"Prompt exceeds 3072: {tok_audit['grpo_train_v2']['max']}"
aud_p = RES / "tokenizer_and_grpo_v2_audit.json"
aud_raw = json.dumps(tok_audit, indent=2) + "\n"
aud_p.write_text(aud_raw, encoding="utf-8", newline="\n")
aud_sha = hashlib.sha256(aud_raw.encode("utf-8")).hexdigest()
print(f"[saved] {aud_p} ({len(aud_raw)} B, sha256={aud_sha[:16]})", flush=True)
print(json.dumps(tok_audit, indent=2), flush=True)

# Log to TEAM_SCRATCHPAD.md
sp_txt = SCRATCH.read_text(encoding="utf-8")
marker = "## Log\n\n"
assert marker in sp_txt
entry = [
    f"### 2026-12-01 22:48 CT — [AGY] `ops-sft-light-h200` (`6b0f9f53…`) Cancellation Inspected + Harder ID-Only `grpo_train_v2.jsonl` & Real Tokenizer Audit VERIFIED on disk",
    "",
    f"- **VERIFIED (`hf jobs inspect {JOB_ID}`):** `stage={stage}`, `message={msg!r}`, `checkpoints/sft-qwen3-4b-ops-light-v1` bucket files = `{len(light_files)}` (log `sft_light_h200_6b0f9f53.log`, `63,575 B`, SHA-256 `0d0c79803b13ed0d`).",
    f"- **VERIFIED (`pipeline/data/grpo_train_v2.jsonl`, `600` rows, `{len(v2_raw)} B`, SHA-256 `{v2_sha[:16]}`):** 100% ID-only (`0` OOD hosts/services/faults, `0` exact overlaps across all 6 existing splits, `100%` oracle pass on `eval_ops` + `HALO_FORMAT_REGEX`), weighted toward hard cells (`150` `fault_present__premise_wrong`, `120` `no_fault__premise_wrong`, `100+100` `evidence_missing`), `{tok_audit['grpo_train_v2_composition']['double_decoy_count']}/600` multi-service double-decoy bundles, `{tok_audit['grpo_train_v2_composition']['by_style']}` style mix.",
    f"- **VERIFIED (Persisted real `Qwen/Qwen3-4B-Instruct-2507` tokenizer audit — `pipeline/results/tokenizer_and_grpo_v2_audit.json`, `{len(aud_raw)} B`, SHA-256 `{aud_sha[:16]}`):** `sft_train` max `{tok_audit['sft_train']['max']}` / `4096`; `grpo_train` max `{tok_audit['grpo_train']['max']}` / `3072`; `grpo_train_v2` min `{tok_audit['grpo_train_v2']['min']}`, median `{tok_audit['grpo_train_v2']['median']}`, p95 `{tok_audit['grpo_train_v2']['p95']}`, max **`{tok_audit['grpo_train_v2']['max']}`** / `3072` (`0` rows truncated).",
    "- **Locks:** none held. `halo-private` tracked files untouched.",
    "",
]
SCRATCH.write_text(sp_txt.replace(marker, marker + "\n".join(entry) + "\n", 1), encoding="utf-8", newline="\n")
print("[ok] TEAM_SCRATCHPAD.md updated", flush=True)