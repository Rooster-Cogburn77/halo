#!/usr/bin/env python3
"""Parameterized two-job HF Jobs online GRPO launcher (det / hybrid / base_det).

Enforces the Day-1/Day-2 invariants before spending compute:
  - save_only_model: true, a versioned grpo_train_vN.jsonl, empty bucket output_dir, warm-start safetensors+tokenizer
  - Halo's own startup refusals for the advantage hooks are checked here at $0 (halo/trainers/grpo/grpo_rules.py): a
    std floor needs scale_rewards group/batch; balance_token_mass needs a token-sum loss, top_entropy_quantile >= 1.0
    and no off_policy_mask_threshold. The run-shape VALUES are the config's; this launcher refuses only what Halo
    would refuse at launch, so a config that drops the floor or the balance still launches.
  - hybrid arm refuses launch without --allow-whitecircle + WHITECIRCLE_API_KEY (passed via secrets=, never env=)
  - vLLM server launches with Halo's recipe flags exactly as in the one proven run (NCCL weight transfer). No
    --generation-config here: that flag is for EVAL servers, whose clients omit fields. Halo's rollout client states
    every sampling field (top_k=0 explicitly, trl_vllm_client.py), so the server's generation_config defaults never
    reach a training request, and the flag would only depart from a proven launch shape.
  - trainer runs with HALO_DATASET_NUM_PROC=1 + sync/settle window; client polls bucket commit before server cancel
  - server cancel runs in finally: on every exit path, and both job logs are kept on every exit path too
  - /pipeline is staged from configs/, data/ and the eval scripts only: results/ (logs, rollouts) and __pycache__/
    never upload (sync_job_volume has no exclude parameter; its signature was read)
  - run_job kwargs verified against huggingface_hub signature
"""
import argparse, functools, hashlib, inspect, json, os, pathlib, re, shutil, sys, tempfile, time
import yaml
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from huggingface_hub import BucketFile, HfApi, JobStage, Volume, cancel_job, fetch_job_logs, get_token, inspect_job, run_job, sync_job_volume, wait_for_job
try:
    from huggingface_hub import TERMINAL_JOB_STAGES
except ImportError:  # defined but not exported at top level in huggingface_hub 2.5.0
    from huggingface_hub._jobs_api import TERMINAL_JOB_STAGES

PIPE = pathlib.Path(__file__).resolve().parent
CFG_DIR = PIPE / "configs"
RES_DIR = PIPE / "results"
HALO_ENV = pathlib.Path(os.environ.get("HALO_ENV") or (PIPE.parents[1] / ".env"))
BUCKET = "RoosterCogburn77/halo-runs"
EXPECTED_SIZE = 8044982080
SERVER_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
TRAINER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
# This bucket returned a transient empty tree once (run_grpo_smoke.py:56-62); an empty tree reads as "output_dir is
# empty", so an empty listing is retried before it is believed.
LIST_ATTEMPTS, LIST_PAUSE_S = 3, 3.0


def stage_name(st) -> str:
    """'RUNNING' for a JobStage member (str(JobStage.RUNNING) is 'JobStage.RUNNING', so str() is not the name) or for a
    raw server string; '' when there is no status."""
    return str(getattr(st, "value", st) or "").upper()


TERMINAL_STAGES = tuple(stage_name(s) for s in TERMINAL_JOB_STAGES)  # COMPLETED, CANCELED, ERROR, DELETED in 2.5.0


def is_live(st) -> bool:
    """Anything not terminal: SCHEDULING and RUNNING today, plus any stage a newer server sends that this SDK keeps as a
    raw string. Derived from the installed enum; a hand-typed list here first read 'SCHEDULED' for 'SCHEDULING'."""
    return stage_name(st) not in TERMINAL_STAGES
# Known bucket state for the dry-run verifier self-test. The smoke launcher's self-test caught a wrong prefix and an
# over-strict rule before anything was paid for. The original negative (the smoke's checkpoint-25, uncommitted) was
# recovered on 2026-12-02, so the negative is now attempt 1's directory, which holds only log/run.log and no weights.
SELFTEST_COMMITTED = ("checkpoints/sft-qwen3-4b-ops-light-v2/", "checkpoint-12")
SELFTEST_UNCOMMITTED = ("checkpoints/grpo-det-smoke-light12/", "checkpoint-25")
ARMS = {
    "det": CFG_DIR / "grpo_qwen3_4b_ops_det.yaml",
    "hybrid": CFG_DIR / "grpo_qwen3_4b_ops_hybrid.yaml",
    "base_det": CFG_DIR / "grpo_qwen3_4b_ops_base_det.yaml",
}


def load_hf_token():
    tok = os.environ.get("HF_TOKEN", "")
    if not tok and HALO_ENV.exists():
        for ln in HALO_ENV.read_text(encoding="utf-8").splitlines():
            if ln.strip().startswith("HF_TOKEN="):
                tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
                break
    tok = tok or (get_token() or "")
    assert tok.startswith("hf_"), "HF_TOKEN missing"
    return tok


def list_bucket_files(api, prefix, attempts=LIST_ATTEMPTS, pause=LIST_PAUSE_S):
    """Bucket-relative {path: size}. An empty listing is retried before it is believed (see LIST_ATTEMPTS)."""
    ents = []
    for attempt in range(attempts):
        ents = list(api.list_bucket_tree(BUCKET, prefix=prefix, recursive=True))
        if ents or attempt == attempts - 1:
            break
        print(f"[bucket] empty listing for {prefix} (attempt {attempt + 1}/{attempts}); retrying in {pause}s", flush=True)
        time.sleep(pause)
    return {e.path[len(prefix):].lstrip("/"): e.size for e in ents if isinstance(e, BucketFile)}


def preflight_and_build(cfg_path, args, list_fn):
    cfg = yaml.safe_load(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
    assert cfg.get("save_only_model") is True, "save_only_model must be true"
    assert re.search(r"grpo_train_v\d+\.jsonl$", str(cfg.get("dataset", ""))), f"dataset must be a versioned grpo_train_vN.jsonl: {cfg.get('dataset')}"
    out_dir = str(cfg.get("output_dir", ""))
    assert out_dir.startswith("/outputs/checkpoints/"), f"bad output_dir: {out_dir}"
    out_prefix = out_dir.removeprefix("/outputs/").strip("/") + "/"
    max_steps, save_steps = int(cfg["max_steps"]), int(cfg["save_steps"])
    assert max_steps > 0 and save_steps > 0 and max_steps % save_steps == 0, (max_steps, save_steps)
    # Halo's own startup refusals (halo/trainers/grpo/grpo_rules.py:124-157), checked here at $0 instead of after the
    # server is billing. The values are the config's; this refuses only what Halo would refuse at launch.
    scale_rewards, std_floor = cfg.get("scale_rewards", "group"), float(cfg.get("scale_rewards_std_floor", 0.0) or 0.0)
    if std_floor > 0 and scale_rewards in (None, False, "none"):
        raise AssertionError(f"scale_rewards_std_floor={std_floor} with scale_rewards={scale_rewards!r}: inert floor, Halo refuses it")
    if cfg.get("balance_token_mass"):
        if cfg.get("loss_type", "dapo") not in ("cispo", "dapo", "dr_grpo"):
            raise AssertionError(f"balance_token_mass with loss_type={cfg.get('loss_type')!r}: not a token-sum loss, Halo refuses it")
        if float(cfg.get("top_entropy_quantile", 1.0)) < 1.0:
            raise AssertionError(f"balance_token_mass with top_entropy_quantile={cfg.get('top_entropy_quantile')}: entropy mask, Halo refuses it")
        if cfg.get("off_policy_mask_threshold") is not None:
            raise AssertionError(f"balance_token_mass with off_policy_mask_threshold={cfg.get('off_policy_mask_threshold')}: off-policy mask, Halo refuses it")
    for r in cfg.get("rewards", []):
        if r.get("source") == "format":
            rx = re.compile(r["pattern"], re.DOTALL)
            # The pattern must accept the known-good targets (the SFT assistant messages are in the exact contract).
            # 2026-12-02: a hand-retyped pattern with a doubled quote in cited_evidence ran a whole 25-step job scoring
            # every 2+-citation completion as a format failure; the model learned to cite one line. Compile-only was
            # not a gate. The dataset is read from the local pipeline/data, which is what gets staged.
            ds_path = PIPE / "data" / pathlib.Path(str(cfg["dataset"])).name
            if ds_path.is_file():
                targets = [m["content"] for l in (PIPE / "data" / "sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
                           for m in json.loads(l).get("messages", []) if m.get("role") == "assistant"]
                acc = sum(1 for t in targets if rx.match(t)) / len(targets) if targets else 0.0
                assert acc >= 0.95, f"format pattern accepts only {acc:.1%} of the {len(targets)} SFT targets -- a regex defect, not a model one; refuse"

    existing_out = list_fn(out_prefix)
    assert not existing_out, f"output_dir not empty in bucket ({out_prefix}): {sorted(existing_out)[:5]}"

    model_path = str(cfg["model_name_or_path"])
    warm_prefix = None
    if model_path.startswith("/outputs/"):
        warm_prefix = model_path.removeprefix("/outputs/").strip("/") + "/"
        warm_files = list_fn(warm_prefix)
        assert warm_files.get("model.safetensors") == EXPECTED_SIZE, f"warm-start weights missing/wrong size in {warm_prefix}: {warm_files}"
        assert "tokenizer.json" in warm_files, f"warm-start tokenizer.json missing in {warm_prefix}"

    has_wc = any(r.get("source") == "whitecircle" for r in cfg.get("rewards", []))
    trainer_secrets = None
    if has_wc:
        assert args.allow_whitecircle, "hybrid config requires explicit --allow-whitecircle (rate-limit gate)"
        wc_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
        assert wc_key, "WHITECIRCLE_API_KEY env var missing for hybrid run"
        trainer_secrets = {"WHITECIRCLE_API_KEY": wc_key}

    tag = pathlib.Path(cfg_path).stem.replace("grpo_qwen3_4b_ops_", "").replace("_", "-")
    group = f"ops-grpo-{tag}-{int(cfg['seed'])}"
    assert "_" not in group, f"underscore not allowed in network_group: {group}"
    cfg_in_container = f"/pipeline/configs/{pathlib.Path(cfg_path).name}"
    # Halo's recipe flags, as in the one proven run (run_grpo_smoke.py; hybrid config header). Deliberately no
    # --generation-config vllm: see the module docstring.
    server_cmd = [
        "vllm", "serve", model_path, "--port", "8000", "--dtype", "auto",
        "--weight-transfer-config", '{"backend":"nccl"}',
        "--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs",
        "--enable-prefix-caching",
    ]
    trainer_cmd = [
        "bash", "-lc",
        f'halo launch grpo/online {cfg_in_container} '
        '-- --vllm_server_host="${HF_NETWORK_GROUP_PREFIX}vllm" --vllm_server_port=8000 '
        f"&& echo === CKPT IN CONTAINER === && ls -lh {out_dir}/checkpoint-*/ "
        f"&& sync && sleep {args.settle_s} && sync && ls -lh {out_dir}/checkpoint-*/",
    ]
    bucket_vol = Volume(type="bucket", source=BUCKET, mount_path="/outputs")
    server_spec = dict(
        image=SERVER_IMAGE, command=server_cmd, flavor=args.flavor, timeout=args.server_timeout,
        name=f"ops-grpo-{tag}-vllm", env={"VLLM_SERVER_DEV_MODE": "1", "HF_HOME": "/outputs/hf"},
        volumes=[bucket_vol], network_group=group, network_aliases=["vllm"],
    )
    trainer_spec = dict(
        image=TRAINER_IMAGE, command=trainer_cmd, flavor=args.flavor, timeout=args.trainer_timeout,
        name=f"ops-grpo-{tag}-trainer",
        env={"HF_HOME": "/outputs/hf", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HALO_DATASET_NUM_PROC": "1"},
        volumes=[bucket_vol], network_group=group,
    )
    if trainer_secrets is not None:
        trainer_spec["secrets"] = trainer_secrets

    valid_kwargs = set(inspect.signature(run_job).parameters)
    for sp_name, sp in (("server", server_spec), ("trainer", trainer_spec)):
        bad = [k for k in sp if k not in valid_kwargs]
        assert not bad, f"{sp_name}_spec has invalid run_job kwargs: {bad}"

    keep = int(cfg.get("save_total_limit", 3))
    all_ckpts = [f"checkpoint-{s}" for s in range(save_steps, max_steps + 1, save_steps)]
    return {
        "tag": tag, "group": group, "out_prefix": out_prefix, "final_ckpt": all_ckpts[-1],
        "expected_ckpts": all_ckpts[-keep:], "server_spec": server_spec, "trainer_spec": trainer_spec,
        "has_wc": has_wc, "model_path": model_path, "warm_prefix": warm_prefix,
    }


def check_all_commit(list_fn, out_prefix, ckpts):
    """Committed = every checkpoint in `ckpts` holds model.safetensors at exactly EXPECTED_SIZE and tokenizer.json.
    A leftover .tmp is informational: a committed checkpoint can keep its .tmp (light SFT ck-6/ck-18 hold both)."""
    files = list_fn(out_prefix)
    per = {ck: (files.get(f"{ck}/model.safetensors") == EXPECTED_SIZE and f"{ck}/tokenizer.json" in files) for ck in ckpts}
    tmps = [k for k in files if k.rsplit("/", 1)[-1].startswith(".tmp")]
    return all(per.values()), per, files, tmps


def print_recovery(plan, per, files, tmps, timeout_s):
    """The server-side copy that recovers a fully uploaded but uncommitted object (the smoke's checkpoint-25 case)."""
    tok_src = (plan["warm_prefix"] or "").rstrip("/")
    tok_note = (f" then copy tokenizer.json / tokenizer_config.json / chat_template.jinja from hf://buckets/{BUCKET}/{tok_src}/"
                if tok_src else " then copy the base model's tokenizer files (GRPO leaves the tokenizer unchanged)")
    for ck in plan["expected_ckpts"]:
        if per.get(ck):
            continue
        ck_tmps = [t for t in tmps if t.startswith(f"{ck}/") and not t.startswith("<")]
        if ck_tmps:
            print(f"[upload] !!! {ck} NOT committed within {timeout_s}s. Recover server-side:{tok_note}\n"
                  f"  hf buckets cp hf://buckets/{BUCKET}/{plan['out_prefix']}{ck_tmps[0]} "
                  f"hf://buckets/{BUCKET}/{plan['out_prefix']}{ck}/model.safetensors", file=sys.stderr, flush=True)
        else:
            print(f"[upload] !!! {ck} NOT committed within {timeout_s}s and no .tmp object under {ck}/ "
                  f"(files={sorted(files)[:12]}); its weights may never have been written", file=sys.stderr, flush=True)


def verifier_self_test(list_fn):
    """Dry-run only: the commit verifier must read a known-committed checkpoint as committed and a known-uncommitted one
    as not, against the real bucket, before anything is paid for."""
    pos_ok, _, pos_files, _ = check_all_commit(list_fn, SELFTEST_COMMITTED[0], [SELFTEST_COMMITTED[1]])
    neg_ok, _, neg_files, neg_tmps = check_all_commit(list_fn, SELFTEST_UNCOMMITTED[0], [SELFTEST_UNCOMMITTED[1]])
    if not pos_ok:
        raise AssertionError(f"upload verifier self-test failed (positive): {SELFTEST_COMMITTED} must read committed; "
                             f"files={dict(list(pos_files.items())[:8])} -- do not launch")
    if neg_ok:
        if neg_files.get(f"{SELFTEST_UNCOMMITTED[1]}/model.safetensors") == EXPECTED_SIZE:
            print(f"[dry-run] verifier NEGATIVE case void: {SELFTEST_UNCOMMITTED} now holds a committed model.safetensors "
                  f"(recovered?); update SELFTEST_UNCOMMITTED", flush=True)
        else:
            raise AssertionError("upload verifier self-test failed: reports committed without model.safetensors at the "
                                 "expected size -- do not launch")
    print(f"[dry-run] verifier self-test OK: positive committed ({len(pos_files)} files); negative not committed, tmp={neg_tmps}", flush=True)
    return {"positive_committed": pos_ok, "negative_not_committed": not neg_ok, "negative_tmp": neg_tmps}


def active_jobs(api):
    """Jobs on the account in any non-terminal stage: the gate the seats ran by hand (hf jobs ls) before every Dec 1
    launch. A job provisioning in SCHEDULING counts."""
    out = []
    for j in api.list_jobs():
        st = getattr(getattr(j, "status", None), "stage", None)
        if is_live(st):
            out.append({"id": getattr(j, "id", None), "stage": stage_name(st) or "<no status>", "image": getattr(j, "docker_image", None)})
    return out


def build_hooks(tok, list_fn):
    """Every library call carries the same token explicitly. The job functions otherwise fall back to whatever token
    is cached on the machine, so a --dry-run (HfApi(token=...)) can pass while a live launch has no credentials."""
    b = lambda f: functools.partial(f, token=tok)
    return {"run_job": b(run_job), "inspect_job": b(inspect_job), "fetch_job_logs": b(fetch_job_logs), "cancel_job": b(cancel_job),
            "wait_for_job": b(wait_for_job), "sync_job_volume": b(sync_job_volume), "list_fn": list_fn, "time": time.time, "sleep": time.sleep}


STAGE_DIR = pathlib.Path(os.environ.get("HALO_PIPELINE_STAGE") or (pathlib.Path(tempfile.gettempdir()) / "halo_pipeline_stage"))
STAGE_DIRS, STAGE_FILES = ("configs", "data"), ("eval_ops.py", "eval_model_cli.py", "remote_eval_jobs_driver.sh")


def stage_pipeline(dest=None):
    """Rebuild the directory that is synced to /pipeline from what a container reads: configs/, data/ and the eval
    scripts. results/ (30+ MB of job logs and rollouts), __pycache__/ and the local launchers never upload.
    sync_job_volume(source, mount_path, *, remote_name, read_only, namespace, token) has no exclude parameter, so the
    source itself is curated; a fixed path keeps the remote subfolder stable, so only changed files re-upload."""
    dest = pathlib.Path(dest or STAGE_DIR)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    n = 0
    for d in STAGE_DIRS:
        shutil.copytree(PIPE / d, dest / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        n += sum(1 for p in (dest / d).rglob("*") if p.is_file())
    for f in STAGE_FILES:
        shutil.copy2(PIPE / f, dest / f)
        n += 1
    return dest, n


def save_logs(hooks, args, tag, srv_id, trn_id):
    """Keep both job logs; one unavailable log never costs the other."""
    out_dir = pathlib.Path(args.log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = {}
    for label, jid in (("server", srv_id), ("trainer", trn_id)):
        if not jid:
            continue
        try:
            raw = "\n".join(hooks["fetch_job_logs"](job_id=jid)) + "\n"
        except Exception as e:
            raw = f"[save_logs] fetch failed for {label} {jid}: {type(e).__name__}: {e}\n"
            print(raw.strip(), file=sys.stderr, flush=True)
        p = out_dir / f"grpo_{tag}_{label}_{jid[:8]}.log"
        p.write_text(raw, encoding="utf-8", newline="\n")
        saved[label] = {"path": str(p), "bytes": len(raw.encode("utf-8")), "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]}
    print(f"[logs] {json.dumps(saved)}", flush=True)
    return saved


def orchestrate(plan, args, hooks):
    srv_id = args.server_job_id
    if srv_id:
        # Resuming onto an existing server: it must be in this arm's group, answer to alias vllm, and serve this arm's
        # model, or the trainer fails after the server has been billing.
        info = hooks["inspect_job"](job_id=srv_id)
        net = getattr(info, "network", None)
        group, aliases = getattr(net, "group", None), list(getattr(net, "aliases", None) or [])
        cmd = [str(x) for x in (getattr(info, "command", None) or [])]
        if group != plan["group"]:
            raise RuntimeError(f"--server-job-id {srv_id} sits in network group {group!r}; the trainer would join {plan['group']!r}")
        if "vllm" not in aliases:
            raise RuntimeError(f"--server-job-id {srv_id} has aliases {aliases}; the trainer dials alias 'vllm'")
        if plan["model_path"] not in cmd:
            raise RuntimeError(f"--server-job-id {srv_id} serves {cmd[2:3]}; arm {plan['tag']} needs {plan['model_path']}")
        print(f"[server] RESUME {srv_id}: group={group} aliases={aliases} model={plan['model_path']}", flush=True)
    else:
        srv = hooks["run_job"](**plan["server_spec"])
        srv_id = srv.id
        print(f"[server] submitted {srv_id}", flush=True)
    trn_id, stage, committed, saved, n_staged = None, None, False, {}, None
    try:
        t0 = hooks["time"]()
        ready = False
        while hooks["time"]() - t0 < args.ready_timeout_s:
            info = hooks["inspect_job"](job_id=srv_id)
            st = getattr(info.status, "stage", str(info.status))
            try:
                log_txt = "\n".join(hooks["fetch_job_logs"](job_id=srv_id))
            except Exception:  # logs can be unavailable in the first seconds; the next poll retries (smoke launcher's guard)
                log_txt = ""
            if any(m in log_txt for m in ("Application startup complete", "Uvicorn running on")):
                ready = True
                break
            if not is_live(st):  # COMPLETED, CANCELED, ERROR or DELETED, per the installed JobStage
                raise RuntimeError(f"server terminated early: {stage_name(st)}")
            hooks["sleep"](args.poll_s)
        if not ready:
            raise TimeoutError("server readiness timeout")

        stage_dir, n_staged = stage_pipeline()
        print(f"[stage] {n_staged} files -> {stage_dir}", flush=True)
        pipe_vol = hooks["sync_job_volume"](str(stage_dir), "/pipeline")
        tspec = {**plan["trainer_spec"], "volumes": [pipe_vol, *plan["trainer_spec"]["volumes"]]}
        trn = hooks["run_job"](**tspec)
        trn_id = trn.id
        print(f"[trainer] submitted {trn_id}", flush=True)

        info = hooks["wait_for_job"](job_id=trn_id, timeout=args.wait_timeout_s)
        stage = getattr(info.status, "stage", str(info.status))
        print(f"[trainer] terminal stage={stage} durations={getattr(info, 'durations', None)}", flush=True)
        per, files, tmps = {}, {}, []
        if stage == "COMPLETED":
            # The trainer job has exited; the commits may still be in flight. Verify EVERY expected checkpoint from
            # here before touching the group. A listing hiccup must not cancel a server mid-commit
            # (run_grpo_smoke.py:75-78).
            t1 = hooks["time"]()
            last = None
            while True:
                try:
                    committed, per, files, tmps = check_all_commit(hooks["list_fn"], plan["out_prefix"], plan["expected_ckpts"])
                except Exception as e:
                    committed, per, tmps = False, {}, [f"<listing error: {e}>"]
                state = (committed, tuple(sorted(per.items())))
                if state != last:
                    print(f"[upload] {hooks['time']()-t1:4.0f}s committed={committed} per_ckpt={per} n_files={len(files)} tmp={tmps}", flush=True)
                    last = state
                if committed or (hooks["time"]() - t1 >= args.upload_timeout_s):
                    break
                hooks["sleep"](args.poll_s)
            if not committed:
                print_recovery(plan, per, files, tmps, args.upload_timeout_s)
    finally:
        # Stop the server's billing first, on every path; then keep the evidence, on every path too.
        try:
            hooks["cancel_job"](job_id=srv_id)
            print(f"[server] cancelled {srv_id}", flush=True)
        except Exception as e:
            print(f"[server] CANCEL FAILED {srv_id}: {e}", file=sys.stderr, flush=True)
        saved = save_logs(hooks, args, plan["tag"], srv_id, trn_id)

    return {"server_id": srv_id, "trainer_id": trn_id, "stage": stage, "committed": committed, "staged_files": n_staged, "logs": saved}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="det")
    ap.add_argument("--config", default=None)
    ap.add_argument("--flavor", default="h200")
    ap.add_argument("--server-timeout", default="75m")
    ap.add_argument("--trainer-timeout", default="60m")
    ap.add_argument("--settle-s", type=int, default=120)
    ap.add_argument("--ready-timeout-s", type=int, default=720)
    ap.add_argument("--wait-timeout-s", type=int, default=3900)
    ap.add_argument("--upload-timeout-s", type=int, default=600)
    ap.add_argument("--poll-s", type=int, default=15)
    ap.add_argument("--server-job-id", default=None)
    ap.add_argument("--log-dir", default=str(RES_DIR))
    ap.add_argument("--allow-whitecircle", action="store_true")
    ap.add_argument("--allow-active-jobs", action="store_true", help="launch even when other jobs are live on the account")
    # 2026-12-02: until today this launcher had only --dry-run (store_true), so a BARE call was live and --submit did not
    # exist -- the opposite of its own docstring and of every other launcher here. A bare wrapper call believed to be a
    # dry run launched the -v2 run (~$1.8) without the operator's word. Now: bare = dry; --submit = live; both = refused.
    ap.add_argument("--submit", action="store_true", help="the operator's word: launch (default: dry run)")
    ap.add_argument("--dry-run", action="store_true", help="explicit dry run (the default); refused together with --submit")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.submit and args.dry_run:
        print("[refuse] --submit and --dry-run together", file=sys.stderr, flush=True)
        return 2
    cfg_path = pathlib.Path(args.config) if args.config else ARMS[args.arm]
    tok = load_hf_token()
    os.environ["HF_TOKEN"] = tok  # one token for every library call, including any get_token() inside the SDK
    api = HfApi(token=tok)
    lfn = lambda pfx: list_bucket_files(api, pfx)
    plan = preflight_and_build(cfg_path, args, lfn)
    print(f"[preflight OK] arm={plan['tag']} group={plan['group']} out={plan['out_prefix']} ckpts={plan['expected_ckpts']} wc={plan['has_wc']}", flush=True)
    act = active_jobs(api)
    if not args.submit:
        safe_tspec = {k: ("<REDACTED>" if k == "secrets" else (repr(v) if k == "volumes" else v)) for k, v in plan["trainer_spec"].items()}
        safe_sspec = {k: (repr(v) if k == "volumes" else v) for k, v in plan["server_spec"].items()}
        print("[dry-run] server :", json.dumps(safe_sspec), flush=True)
        print("[dry-run] trainer:", json.dumps(safe_tspec), flush=True)
        print(f"[dry-run] active jobs on the account: {json.dumps(act) if act else 'none'}", flush=True)
        print(f"[dry-run] {json.dumps(verifier_self_test(lfn))} -- nothing submitted", flush=True)
        print("[dry-run] all checks passed. The launch is this same command with --submit: stage, submit, wait, verify every checkpoint, cancel the server, keep the logs.", flush=True)
        return 0
    others = [j for j in act if j["id"] != args.server_job_id]
    if others and not args.allow_active_jobs:
        print(f"[refuse] {len(others)} other job(s) live on the account: {json.dumps(others)}; "
              f"pass --allow-active-jobs to launch anyway", file=sys.stderr, flush=True)
        return 3
    hooks = build_hooks(tok, lfn)
    res = orchestrate(plan, args, hooks)
    print("[done]", json.dumps(res), flush=True)
    return 0 if (res["stage"] == "COMPLETED" and res["committed"]) else 2


if __name__ == "__main__":
    sys.exit(main())
