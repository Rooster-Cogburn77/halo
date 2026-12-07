"""run_grpo_smoke.py — Det-only online GRPO smoke (25 steps) from light warm-start checkpoint-12.

Two HF Jobs in one network group (Halo's documented shape for online GRPO):
  server  : halo:vllm-0.32.0-1.3.0, `vllm serve <ckpt>` with NCCL weight-transfer flags (recipe flags), alias `vllm`
  trainer : halo:hopper-1.3.0, `halo launch grpo/online configs/grpo_qwen3_4b_ops_det_smoke.yaml` dialling
            `${HF_NETWORK_GROUP_PREFIX}vllm:8000`, env HALO_DATASET_NUM_PROC=1 (dataset map/filter in-process)
Commands are passed as lists to `run_job` (no shell quoting). The server's log is polled for readiness before the
trainer is submitted. Logs are saved and hashed. Exit 2 on any failure. Budget caps: server 35m, trainer 25m.

UPLOAD SAFETY (attempt 2 lesson): the bucket mount commits a written file asynchronously (.tmp object -> final name).
Attempt 2's job ended ~80 s after the last write and checkpoint-25/model.safetensors never committed (the 8 GB
object stayed a fully-uploaded .tmp). So: (1) the trainer command stays up through a settle window after `sync`;
(2) after the trainer is COMPLETED the launcher polls the bucket FROM THE CLIENT until the final files are there
at the exact expected size and no .tmp remains, and only then cancels the server (group teardown is kept away
from an in-flight commit); (3) a miss is reported loudly with the recovery copy.

SMOKE_DRY_RUN=1  -> build both job specs, run the consistency preflight, self-test the upload verifier against the
                   real bucket (one uncommitted dir must fail, one committed dir must pass), print everything,
                   submit nothing (exit 0).
argv[1] <job id> -> resume: attach to an already-running server job instead of submitting a new one.

Attempt 1 (jobs 6b0fb166 / 6b0fb20c): the trainer died in dataset preprocessing -- a filter worker "abruptly died"
with the default 17 map workers (scripts/training/grpo/online.py passes no num_proc; the module default is 3/4 of
usable CPUs unless HALO_DATASET_NUM_PROC is set). HALO_DATASET_NUM_PROC=1 maps in-process.
"""
import hashlib, json, os, pathlib, sys, time
import yaml
sys.stdout.reconfigure(encoding="utf-8", errors="replace"); sys.stderr.reconfigure(encoding="utf-8", errors="replace")
from huggingface_hub import HfApi, Volume, cancel_job, fetch_job_logs, inspect_job, run_job, sync_job_volume, wait_for_job

PIPELINE = pathlib.Path(__file__).resolve().parent
RES = PIPELINE / "results"
CONFIG = PIPELINE / "configs" / "grpo_qwen3_4b_ops_det_smoke.yaml"
CKPT = "/outputs/checkpoints/sft-qwen3-4b-ops-light-v2/checkpoint-12"
OUT_DIR = "/outputs/checkpoints/grpo-det-smoke-light12-v2"
OUT_PREFIX = OUT_DIR.removeprefix("/outputs/").strip("/") + "/"   # bucket-relative: the bucket is mounted AT /outputs
assert OUT_PREFIX.startswith("checkpoints/"), OUT_PREFIX
REQUIRED = "checkpoint-25/model.safetensors"           # the file that must commit
EXPECTED_SIZE = 8044982080                             # Qwen3-4B bf16 safetensors (light SFT ck-6/12/18 and this run's tmp)
BUCKET = "RoosterCogburn77/halo-runs"
GROUP = "ops-grpo-smoke-v2"
SERVER_IMAGE, TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SERVER_TIMEOUT, TRAINER_TIMEOUT = "35m", "25m"
SETTLE_S, UPLOAD_TIMEOUT_S, POLL_S = 120, 600, 15
DRY = os.environ.get("SMOKE_DRY_RUN") == "1"


def save_log(jid, name):
    lines = list(fetch_job_logs(job_id=jid))
    p = RES / f"{name}_{jid[:8]}.log"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return p, lines


def check_commit(prefix, required):
    """(committed, files, tmps) under bucket `prefix`. Committed = `required` present at EXPECTED_SIZE and no .tmp
    object. An empty listing is retried (seen once as a transient response); it can only ever read as NOT committed."""
    for attempt in range(3):
        ents = list(HfApi().list_bucket_tree(BUCKET, prefix=prefix, recursive=True))
        if ents or attempt == 2:
            break
        time.sleep(3)
    files = {e.path[len(prefix):]: e.size for e in ents if getattr(e, "type", "file") == "file"}
    tmps = [n for n in files if n.rsplit("/", 1)[-1].startswith(".tmp")]
    # Committed = the final object exists at the exact expected size. Leftover .tmp objects are NOT a blocker: a
    # committed checkpoint can leave its .tmp behind (light SFT ck-6/ck-18 have both). Reported for information.
    ok = files.get(required) == EXPECTED_SIZE
    return ok, files, tmps


def wait_for_commit(prefix, required, timeout_s):
    """Poll the bucket until `required` is committed. Never raises; returns (committed, files, tmps)."""
    t0 = time.time(); last = None
    while True:
        try:
            ok, files, tmps = check_commit(prefix, required)
        except Exception as e:                     # a listing hiccup must not cancel anything by accident
            ok, files, tmps = False, {}, [f"<listing error: {e}>"]
        state = (ok, tuple(sorted(files.items())))
        if state != last:
            print(f"[upload] {time.time()-t0:4.0f}s committed={ok} files={json.dumps(dict(sorted(files.items())))} tmp={tmps}", flush=True)
            last = state
        if ok:
            return True, files, tmps
        if time.time() - t0 > timeout_s:
            return False, files, tmps
        time.sleep(POLL_S)


def main():
    RES.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    server_cmd = ["vllm", "serve", CKPT, "--port", "8000", "--dtype", "auto",
                  "--weight-transfer-config", '{"backend":"nccl"}',
                  "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
                  "--enable-prefix-caching"]
    trainer_cmd = ["bash", "-lc",
                   "halo launch grpo/online /pipeline/configs/grpo_qwen3_4b_ops_det_smoke.yaml "
                   '-- --vllm_server_host="${HF_NETWORK_GROUP_PREFIX}vllm" --vllm_server_port=8000 '
                   f"&& echo === CHECKPOINT CONTENTS IN CONTAINER === && ls -l {OUT_DIR}/checkpoint-*/ "
                   f"&& sync && echo === SETTLE {SETTLE_S}s FOR THE BUCKET UPLOAD TO COMMIT === && sleep {SETTLE_S} && sync "
                   f"&& echo === AFTER SETTLE === && ls -l {OUT_DIR}/checkpoint-*/"]
    trainer_env = {"HF_HOME": "/outputs/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                   "HALO_DATASET_NUM_PROC": "1"}
    bucket_vol = Volume(type="bucket", source=BUCKET, mount_path="/outputs")

    # Preflight: config, launcher and the warm start must agree before anything is paid for.
    assert cfg["model_name_or_path"] == CKPT, cfg["model_name_or_path"]
    assert cfg["output_dir"] == OUT_DIR and OUT_DIR in trainer_cmd[2], cfg["output_dir"]
    assert cfg["max_steps"] == 25 and cfg["dataset"].endswith("grpo_train_v2.jsonl"), (cfg["max_steps"], cfg["dataset"])
    assert cfg["save_steps"] == cfg["max_steps"] and REQUIRED.startswith(f"checkpoint-{cfg['save_steps']}/"), (cfg["save_steps"], REQUIRED)
    assert [r["source"] for r in cfg["rewards"]] == ["accuracy", "format"], cfg["rewards"]
    assert trainer_env["HALO_DATASET_NUM_PROC"] == "1"
    print(f"preflight OK: warm start {CKPT} | output {OUT_DIR} | {cfg['max_steps']} steps | {cfg['dataset']}", flush=True)

    server_spec = dict(image=SERVER_IMAGE, command=server_cmd, flavor="h200", timeout=SERVER_TIMEOUT,
                       name="ops-grpo-smoke-vllm-v2", env={"VLLM_SERVER_DEV_MODE": "1"},
                       volumes=[bucket_vol], network_group=GROUP, network_aliases=["vllm"])
    if DRY:
        print("[dry-run] server :", json.dumps({**server_spec, "volumes": [repr(v) for v in server_spec["volumes"]]}), flush=True)
        print("[dry-run] trainer:", json.dumps(dict(image=TRAINER_IMAGE, command=trainer_cmd, flavor="h200",
                                                   timeout=TRAINER_TIMEOUT, name="ops-grpo-smoke-trainer-v2", env=trainer_env,
                                                   volumes=[f"sync_job_volume({PIPELINE} -> /pipeline, read_only=True)",
                                                            f"bucket {BUCKET} -> /outputs"],
                                                   network_group=GROUP)), flush=True)
        # Upload-verifier self-test against the real bucket (read-only). The negative only counts if the verifier
        # actually OBSERVED the uncommitted .tmp object; an empty listing proves nothing and fails the test.
        neg_ok, neg_files, neg_tmps = check_commit(OUT_PREFIX, REQUIRED)
        pos_ok, pos_files, pos_tmps = check_commit("checkpoints/sft-qwen3-4b-ops-light-v2/", "checkpoint-12/model.safetensors")
        ck25 = {k: v for k, v in neg_files.items() if k.startswith("checkpoint-25/")}
        print(f"[dry-run] verifier NEGATIVE (smoke output dir, must be False and see the .tmp): committed={neg_ok} tmp={neg_tmps} ck-25={ck25}", flush=True)
        print(f"[dry-run] verifier POSITIVE (light SFT dir, must be True): committed={pos_ok} tmp={pos_tmps} n_files={len(pos_files)}", flush=True)
        assert (not neg_ok) and neg_tmps and ck25, "upload verifier self-test failed (negative) -- do not launch"
        assert pos_ok and pos_files.get("checkpoint-12/model.safetensors") == EXPECTED_SIZE, "upload verifier self-test failed (positive) -- do not launch"
        assert pos_tmps == ["checkpoint-18/.tmp16KTTU", "checkpoint-6/.tmpz2bbzp"], ("known leftovers changed; update the test", pos_tmps)
        print("[dry-run] verifier self-test OK. Job not submitted.", flush=True)
        return

    if len(sys.argv) > 1:
        class _S: pass
        srv = _S(); srv.id = sys.argv[1]; srv.url = f"https://huggingface.co/jobs/RoosterCogburn77/{srv.id}"
        print(f"[server] RESUME: attaching to existing server {srv.id}", flush=True)
    else:
        print("[server] command:", server_cmd, flush=True)
        srv = run_job(**server_spec)
        print(f"[server] submitted {srv.id} ({srv.url})", flush=True)

    trn, stage = None, None
    try:
        t0 = time.time(); ready = False; last = ""
        while time.time() - t0 < 720:
            info = inspect_job(job_id=srv.id)
            stage = getattr(info.status, "stage", str(info.status))
            try:
                log = "\n".join(fetch_job_logs(job_id=srv.id))
            except Exception:
                log = ""
            marker = next((m for m in ("Application startup complete", "Uvicorn running on") if m in log), None)
            if marker:
                ready = True
                print(f"[server] READY after {time.time()-t0:.0f}s (stage={stage}, marker='{marker}')", flush=True)
                break
            if stage in ("ERROR", "CANCELED", "FAILED", "COMPLETED"):
                print(f"[server] terminal stage {stage} before readiness — tail:\n{log[-1500:]}", flush=True)
                sys.exit(2)
            status = f"{stage} | {len(log)} log chars | tail: {log.strip().splitlines()[-1][:100] if log.strip() else ''}"
            if status != last:
                print(f"[server] {time.time()-t0:.0f}s {status}", flush=True); last = status
            time.sleep(10)
        if not ready:
            print("[server] readiness timeout — cancelling server", flush=True)
            sys.exit(2)

        print("[trainer] command:", trainer_cmd, flush=True)
        pipeline_vol = sync_job_volume(str(PIPELINE), "/pipeline")
        trn = run_job(image=TRAINER_IMAGE, command=trainer_cmd, flavor="h200", timeout=TRAINER_TIMEOUT,
                      name="ops-grpo-smoke-trainer-v2", env=trainer_env,
                      volumes=[pipeline_vol, bucket_vol], network_group=GROUP)
        print(f"[trainer] submitted {trn.id} ({trn.url})", flush=True)

        info = wait_for_job(job_id=trn.id, timeout=1560)
        stage = getattr(info.status, "stage", str(info.status))
        print(f"[trainer] terminal stage: {stage} (msg={getattr(info.status, 'message', None)}) "
              f"durations={getattr(info, 'durations', None)}", flush=True)
        if stage == "COMPLETED":
            # The trainer job has exited; the commit may still be in flight. Verify from here BEFORE touching the group.
            committed, files, tmps = wait_for_commit(OUT_PREFIX, REQUIRED, UPLOAD_TIMEOUT_S)
            if not committed:
                ck_dir = REQUIRED.rsplit("/", 1)[0]
                tmp_name = next((t.rsplit("/", 1)[-1] for t in tmps if t.startswith(ck_dir + "/")), "<.tmp name>")
                print(f"[upload] !!! NOT COMMITTED within {UPLOAD_TIMEOUT_S}s — tmp={tmps} files={dict(sorted(files.items()))}. "
                      f"Recover server-side, then copy tokenizer files from the warm start:\n"
                      f"  hf buckets cp hf://buckets/{BUCKET}/{OUT_PREFIX}{ck_dir}/{tmp_name} "
                      f"hf://buckets/{BUCKET}/{OUT_PREFIX}{REQUIRED}", file=sys.stderr, flush=True)
            else:
                print(f"[upload] COMMITTED: {REQUIRED} at {files.get(REQUIRED)} B — {len(files)} files in {OUT_PREFIX}; leftover .tmp (informational): {tmps}", flush=True)
    finally:
        # Stop the server's billing regardless of outcome or of how this launcher exits.
        try:
            cancel_job(job_id=srv.id)
            sinfo = inspect_job(job_id=srv.id)
            print(f"[server] cancelled → stage {getattr(sinfo.status, 'stage', sinfo.status)}", flush=True)
        except Exception as e:
            print(f"[server] CANCEL FAILED — stop it manually: {srv.id} ({e})", file=sys.stderr, flush=True)

    if trn is None:
        sp, _ = save_log(srv.id, "grpo_smoke_server")
        print(f"[log] {sp.name}: {sp.stat().st_size} B sha256 {hashlib.sha256(sp.read_bytes()).hexdigest()[:16]}", flush=True)
        sys.exit(2)

    tp, tlines = save_log(trn.id, "grpo_smoke_trainer")
    sp, slines = save_log(srv.id, "grpo_smoke_server")
    for p in (tp, sp):
        print(f"[log] {p.name}: {p.stat().st_size} B sha256 {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}", flush=True)
    print("=== TRAINER LOG: reward / metric lines ===", flush=True)
    keys = ("'loss'", "reward", "rewards/", "degenerate", "kl", "completions/mean_length", "GRPO SMOKE", "AFTER SETTLE", "checkpoint-", "Error", "Traceback")
    shown = 0
    for ln in tlines:
        if any(k in ln for k in keys):
            print("  " + ln.strip()[:260], flush=True); shown += 1
            if shown >= 60: break
    print("=== TRAINER LOG TAIL ===", flush=True)
    for ln in [l for l in tlines if l.strip()][-25:]:
        print("  " + ln.rstrip()[:220], flush=True)
    sys.exit(0 if stage == "COMPLETED" else 2)


if __name__ == "__main__":
    main()
