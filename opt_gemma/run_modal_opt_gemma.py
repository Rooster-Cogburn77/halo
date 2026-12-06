#!/usr/bin/env python3
"""Modal Sandbox runner for opt-gemma CPU gate, GPU parity, and reference compare.py.

Uses modal.Sandbox + public.ecr.aws/whitecircle/halo:hopper-1.3.0 (Python 3.12 inside the image,
bypassing workstation Python 3.14 Function version conflicts), caches upstream Halo git history
at exact commit 2e91de0e3aab1387d608845ecc3ec119c7924775 plus HF weights/datasets on a persistent
Modal Volume, and overlays only our local opt-gemma changes (~35 KB pure LF).

Dry-run by default: pass --go to launch a Modal Sandbox.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import os
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import threading

OPT_REPO = pathlib.Path(os.environ.get("OPT_GEMMA_REPO", pathlib.Path(__file__).resolve().parents[1]))
OUT_DIR = pathlib.Path(os.environ.get("OPT_GEMMA_OUT_DIR", OPT_REPO / "opt_gemma" / "results_local"))
PROFILE_SCRIPT = pathlib.Path(os.environ.get("OPT_GEMMA_PROFILE_SCRIPT", pathlib.Path(__file__).resolve().parent / "profile_gemma4_modal.py"))
BASE_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
UPSTREAM_REPO_URL = "https://github.com/whitecircle/halo.git"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
APP_NAME = "halo-opt-gemma"
VOL_NAME = "halo-opt-gemma-cache"
MOUNT = "/vol"

RUNG_SPECS = {
    "cpu-gate": {
        "gpu": None,
        "cpu": 8,
        "memory": 16384,
        "timeout": 1200,
        "est_usd": "~$0.02",
        "needs_hf_secret": False,
    },
    "gpu-parity": {
        "gpu": "H200",
        "cpu": 4,
        "memory": (16384, 32768),
        "timeout": 1200,
        "est_usd": "~$0.25",
        "needs_hf_secret": False,
    },
    "profile": {
        "gpu": "H200:2",
        "cpu": 16,
        "memory": 131072,
        "timeout": 2700,
        "est_usd": "~$1.00-$1.50",
        "needs_hf_secret": True,
    },
    "smoke-compare": {
        "gpu": "H200:2",
        "cpu": 16,
        "memory": 131072,
        "timeout": 5400,
        "est_usd": "~$3-$4",
        "needs_hf_secret": True,
    },
    "full-compare": {
        "gpu": "H200:2",
        "cpu": 16,
        "memory": 131072,
        "timeout": 18000,
        "est_usd": "~$16-$19",
        "needs_hf_secret": True,
    },
    "measure": {
        "gpu": "H200:2",
        "cpu": 16,
        "memory": 131072,
        "timeout": 2400,
        "est_usd": "~$1.50-$2.50",
        "needs_hf_secret": True,
    },
}


def collect_changed_files(repo: pathlib.Path) -> tuple[list[str], list[str]]:
    """Return (present_paths, deleted_paths) relative to BASE_COMMIT, LF-verified."""
    status = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "-uall"], text=True
    )
    present: list[str] = []
    deleted: list[str] = []
    for line in status.splitlines():
        if not line.strip():
            continue
        code = line[:2]
        rel = line[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1]
        if "D" in code:
            deleted.append(rel)
        else:
            present.append(rel)
    diff_committed = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--name-status", BASE_COMMIT, "HEAD"], text=True
    )
    for line in diff_committed.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        code, rel = parts[0], parts[-1]
        if code.startswith("D"):
            if rel not in deleted and rel not in present:
                deleted.append(rel)
        elif rel not in present:
            present.append(rel)
    return sorted(set(present)), sorted(set(deleted))


def build_overlay_tar(repo: pathlib.Path, out_tar: pathlib.Path) -> tuple[list[str], list[str]]:
    present, deleted = collect_changed_files(repo)
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in present:
            full = repo / rel
            data = full.read_bytes()
            if b"\r\n" in data:
                raise ValueError(f"CRLF detected in {rel}; refusing to package")
            info = tarfile.TarInfo(name=rel.replace("\\", "/"))
            info.size = len(data)
            info.mode = 0o755 if rel.endswith(".sh") else 0o644
            tf.addfile(info, io.BytesIO(data))
        manifest = json.dumps({"base": BASE_COMMIT, "present": present, "deleted": deleted}, indent=2).encode()
        m_info = tarfile.TarInfo(name=".l3_overlay_manifest.json")
        m_info.size = len(manifest)
        m_info.mode = 0o644
        tf.addfile(m_info, io.BytesIO(manifest))
    return present, deleted


def assert_kit_untouched(repo: pathlib.Path) -> None:
    diff = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "--name-only", BASE_COMMIT, "--", "scripts/benchmarks/reference/"], text=True
    ).strip()
    untracked = subprocess.check_output(
        ["git", "-C", str(repo), "status", "--porcelain", "--", "scripts/benchmarks/reference/"], text=True
    ).strip()
    if diff or untracked:
        raise SystemExit(f"REFUSING: scripts/benchmarks/reference/ modified (kit_modified must stay false):\n{diff}\n{untracked}")


def build_head_bundle(repo: pathlib.Path, out_bundle: pathlib.Path) -> str:
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise SystemExit(f"compare/measure rungs require a clean local commit; uncommitted changes:\n{dirty}")
    head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    subprocess.check_call(["git", "-C", str(repo), "bundle", "create", str(out_bundle), f"{BASE_COMMIT}..HEAD"])
    return head_sha


def build_setup_script(use_bundle: bool = False, head_sha: str = "") -> str:
    return f"""set -euo pipefail
export NVIDIA_VISIBLE_DEVICES=all
sysctl -w net.ipv4.ip_local_port_range="32768 60999" 2>/dev/null || true
export HF_HOME={MOUNT}/hf_cache
export HALO_DATA_ROOT={MOUNT}/halo_data
export TRITON_CACHE_DIR={MOUNT}/triton_cache
export TORCHINDUCTOR_CACHE_DIR={MOUNT}/inductor_cache
mkdir -p "$HF_HOME" "$HALO_DATA_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" {MOUNT}/refroot

echo "== env =="
python3 --version
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
fi
df -h / {MOUNT}

if [ ! -d {MOUNT}/repo.git ]; then
  echo "== cloning upstream Halo bare mirror into {MOUNT}/repo.git =="
  git clone --bare --branch competition {UPSTREAM_REPO_URL} {MOUNT}/repo.git
fi
if ! git --git-dir={MOUNT}/repo.git cat-file -e {BASE_COMMIT}^{{commit}} 2>/dev/null; then
  git --git-dir={MOUNT}/repo.git fetch origin competition:competition || git --git-dir={MOUNT}/repo.git fetch --all
fi

rm -rf /work/halo
mkdir -p /work
git clone --no-hardlinks {MOUNT}/repo.git /work/halo
cd /work/halo
git config core.autocrlf false
{"""git fetch /tmp/l3_head.bundle HEAD
git checkout --detach """ + head_sha + """
git checkout -b opt-gemma
git rev-parse HEAD""" if use_bundle else f"""git checkout --detach {BASE_COMMIT}
git checkout -b opt-gemma
tar -xzf /tmp/l3_overlay.tar.gz -C /work/halo
python3 - <<'PY'
import json, pathlib
m = json.loads(pathlib.Path("/work/halo/.l3_overlay_manifest.json").read_text())
for rel in m["deleted"]:
    p = pathlib.Path("/work/halo") / rel
    if p.exists():
        p.unlink()
pathlib.Path("/work/halo/.l3_overlay_manifest.json").unlink()
print("Overlay applied:", len(m["present"]), "present,", len(m["deleted"]), "deleted")
PY
git status --short"""}
"""


def build_rung_script(
    rung: str, points: str, repeats: int, extra_env: str, *, use_bundle: bool = False, head_sha: str = "", out_name: str = ""
) -> str:
    setup = build_setup_script(use_bundle=use_bundle, head_sha=head_sha)
    if rung == "cpu-gate":
        body = """set -euo pipefail
cd /work/halo
export PYTHONPATH=/work/halo PYTHONUNBUFFERED=1
RUFF_FILES="halo/distributed/fsdp.py halo/kernels/wide_head_attention.py halo/kernels/grad_norm.py halo/kernels/gemma4_rope.py halo/kernels/causal_softmax.py halo/kernels/gemma4_router_scale.py halo/distributed/expert_parallel/families/gemma4.py halo/models/attention/sdpa_flex_sliding.py halo/trainers/parallelism/grad_clipping.py halo/trainers/parallelism/grad_sync.py halo/model_loading/liger/cross_entropy.py halo/model_loading/liger/dispatch.py halo/model_loading/liger/family_specs.py halo/optimizers/adamw_bf16.py tests/cpu/optimizers/test_adamw_bf16_fused_launch.py tests/cpu/model_loading/test_liger_effective_config.py tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/model_loading/test_liger_head_transform.py tests/cpu/model_loading/test_liger_routed_experts.py tests/cpu/model_loading/test_liger_upstream_delegation.py tests/gpu/models/test_gemma4_opt_parity.py tests/gpu/manifest.py"
echo "== ruff check =="
ruff check $RUFF_FILES
echo "== ruff format --check =="
ruff format --check --diff $RUFF_FILES
echo "== docs check_links =="
bash scripts/docs/check_links.sh
echo "== pytest cpu conventions + model_loading =="
(while sleep 20; do echo "[hb $(date +%H:%M:%S)]"; done) & HB=$!
trap "kill $HB 2>/dev/null || true" EXIT
timeout 900 pytest -q -n 8 --ignore=tests/cpu/model_loading/test_full_weights_on_every_rank.py \
  --ignore=tests/cpu/conventions/test_first_step_capture.py \
  --ignore=tests/cpu/conventions/test_first_step_checks.py \
  --ignore=tests/cpu/conventions/test_gloo_harness.py \
  --ignore=tests/cpu/conventions/test_group_max_abs_diff.py \
  --ignore=tests/cpu/conventions/test_harness_family_rosters.py \
  --ignore=tests/cpu/conventions/test_host_peak_rss.py \
  --ignore=tests/cpu/conventions/test_offline_grpo_oracles.py \
  --ignore=tests/cpu/conventions/test_port_allocation.py \
  --ignore=tests/cpu/conventions/test_routed_first_step.py \
  --ignore=tests/cpu/conventions/test_weight_update_checks.py \
  -k "not test_two_ranks_with_different_global_seeds_load_the_same_weights" \
  tests/cpu/conventions/ tests/cpu/model_loading/ tests/cpu/models/test_head_transform.py tests/cpu/optimizers/ tests/cpu/parallelism/test_fsdp2_shards_every_backbone.py
kill $HB 2>/dev/null || true; wait $HB 2>/dev/null || true
"""
        return setup + "\n" + body
    if rung == "gpu-parity":
        body = f"""set -euo pipefail
cd /work/halo
export PYTHONPATH=/work/halo
{extra_env}
echo "== check NVIDIA_VISIBLE_DEVICES=all CUDA init =="
NVIDIA_VISIBLE_DEVICES=all python3 -c "import torch; print('cuda_avail_with_all:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
RUFF_GPU="halo/distributed/fsdp.py halo/kernels/wide_head_attention.py halo/kernels/grad_norm.py halo/kernels/gemma4_rope.py halo/kernels/causal_softmax.py halo/kernels/gemma4_router_scale.py halo/distributed/expert_parallel/families/gemma4.py halo/models/attention/sdpa_flex_sliding.py halo/model_loading/liger/cross_entropy.py halo/trainers/parallelism/grad_clipping.py halo/trainers/parallelism/grad_sync.py halo/optimizers/adamw_bf16.py tests/gpu/models/test_gemma4_opt_parity.py"
echo "== ruff check + format --check (opt-gemma) =="
ruff check $RUFF_GPU
ruff format --check --diff $RUFF_GPU
(while sleep 20; do echo "[hb $(date +%H:%M:%S)]"; done) & HB=$!
trap "kill $HB 2>/dev/null || true" EXIT
rc_all=0
run_gate() {{
  local name="$1"; shift
  echo "== $name =="
  local r=0
  "$@" || r=$?
  echo "== $name rc=$r =="
  if [ "$r" -ne 0 ]; then rc_all=1; fi
}}
run_gate "test_gemma4_opt_parity" python3 tests/gpu/models/test_gemma4_opt_parity.py
run_gate "test_sdpa_flex_sliding" python3 tests/gpu/kernels/test_sdpa_flex_sliding.py
run_gate "test_liger_family_kernels" python3 tests/gpu/kernels/test_liger_family_kernels.py
run_gate "test_adamw_bf16" python3 tests/gpu/optimizers/test_adamw_bf16.py
run_gate "test_family_packing_isolation (gemma4, liger, 1gpu)" torchrun --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29614 tests/gpu/data/test_family_packing_isolation.py --family gemma4 --liger
kill $HB 2>/dev/null || true; wait $HB 2>/dev/null || true
echo "== GPU_PARITY_SUMMARY rc_all=$rc_all =="
exit $rc_all
"""
        return setup + "\n" + body
    if rung == "profile":
        body = f"""set -euo pipefail
cd /work/halo
export PYTHONPATH=/work/halo
{extra_env}
echo "== sysctl + cuda check =="
sysctl -w net.ipv4.ip_local_port_range="32768 60999" 2>&1 || true
cat /proc/sys/net/ipv4/ip_local_port_range || true
python3 -c "import os, torch; print('NVIDIA_VISIBLE_DEVICES=', os.environ.get('NVIDIA_VISIBLE_DEVICES'), 'cuda_count=', torch.cuda.device_count())"
if [ "${{SKIP_OPT_FUSED:-0}}" != "1" ]; then
  echo "== test_adamw_bf16_fused (2x H200 SM90 bit-exact gate) =="
  torchrun --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29611 tests/gpu/optimizers/test_adamw_bf16_fused.py
fi
if [ "${{RUN_2GPU_GATES:-0}}" = "1" ]; then
  echo "== test_family_packing_isolation (gemma4, liger, 1gpu) =="
  torchrun --nproc_per_node=1 --master_addr=127.0.0.1 --master_port=29614 tests/gpu/data/test_family_packing_isolation.py --family gemma4 --liger
  echo "== test_family_packing_isolation (gemma4, ep=2) =="
  torchrun --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29612 tests/gpu/data/test_family_packing_isolation.py --family gemma4 --ep 2
  echo "== test_ep_family_vs_reference (gemma4_text, ep=2) =="
  torchrun --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29613 tests/gpu/parallelism/ep/test_ep_family_vs_reference.py --family gemma4_text
fi
export PYTHONUNBUFFERED=1
(while sleep 20; do echo "[hb $(date +%H:%M:%S)]"; done) & HB=$!
trap "kill $HB 2>/dev/null || true" EXIT
python3 /tmp/profile_gemma4_modal.py {BASE_COMMIT} {MOUNT}/refroot
kill $HB 2>/dev/null || true; wait $HB 2>/dev/null || true
"""
        return setup + "\n" + body
    if rung == "measure":
        pt = points or "4096x1"
        body = f"""set -euo pipefail
export PYTHONPATH=/work/halo PYTHONUNBUFFERED=1
{extra_env}
(while sleep 20; do echo "[hb $(date +%H:%M:%S)]"; done) & HB=$!
trap "kill $HB 2>/dev/null || true" EXIT
run_cold() {{
  local side="$1" tree="$2"
  local root="/tmp/cold_${{side}}_root" hf="/tmp/cold_${{side}}_hf"
  rm -rf "$root" "$hf"
  mkdir -p "$root" "$hf"
  echo "=== COLD MEASURE $side ($tree) point={pt} ==="
  local t0 t1
  t0=$(date +%s)
  (cd "$tree" && HF_HOME="$hf" HALO_DATA_ROOT="$root/halo_data" TRITON_CACHE_DIR="$root/triton" TORCHINDUCTOR_CACHE_DIR="$root/inductor" PYTHONPATH="$tree" \
    python3 scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point {pt} --root "$root")
  t1=$(date +%s)
  echo "COLD_WALL_SECONDS $side $((t1 - t0))"
  rm -rf "$root" "$hf"
}}
rm -rf /work/base
git clone --no-hardlinks {MOUNT}/repo.git /work/base
git -C /work/base checkout --detach {BASE_COMMIT}
run_cold head /work/halo
run_cold base /work/base
"""
        return setup + "\n" + body
    pts_arg = f"--points {points}" if points else ""
    out_dir = (
        f"{MOUNT}/refroot/{out_name}"
        if out_name
        else f"{MOUNT}/refroot/smoke_gemma4_w1"
        if rung == "smoke-compare"
        else f"{MOUNT}/refroot/results/gemma4-26b-a4b-sft-ep2"
    )
    body = f"""set -euo pipefail
cd /work/halo
export PYTHONPATH=/work/halo PYTHONUNBUFFERED=1
{extra_env}
{"HEAD_SHA=$(git rev-parse HEAD)" if use_bundle else """git config user.name "opt-gemma-local"
git config user.email "opt-gemma@local"
git add -A
GIT_AUTHOR_DATE="2026-12-01T00:00:00Z" GIT_COMMITTER_DATE="2026-12-01T00:00:00Z" git commit -m "opt-gemma candidate" --no-verify
HEAD_SHA=$(git rev-parse HEAD)"""}
echo "== compare.py run gemma4-26b-a4b-sft-ep2 base={BASE_COMMIT} head=$HEAD_SHA repeats={repeats} points={points or 'ALL'} =="
(while sleep 20; do echo "[hb $(date +%H:%M:%S)]"; done) & HB=$!
trap "kill $HB 2>/dev/null || true" EXIT
RUN_RC=0
python3 scripts/benchmarks/reference/compare.py run \
  gemma4-26b-a4b-sft-ep2 \
  --base {BASE_COMMIT} \
  --repeats {repeats} \
  --root {MOUNT}/refroot \
  --out {out_dir} \
  {pts_arg} || RUN_RC=$?
kill $HB 2>/dev/null || true; wait $HB 2>/dev/null || true
echo "== compare.py report (run_rc=$RUN_RC) =="
python3 scripts/benchmarks/reference/compare.py report {out_dir} || true
if [ -f {out_dir}/result.json ]; then
  echo "== RESULT_JSON_BEGIN =="
  cat {out_dir}/result.json
  echo ""
  echo "== RESULT_JSON_END =="
fi
exit $RUN_RC
"""
    return setup + "\n" + body


def main() -> int:
    parser = argparse.ArgumentParser(description="Run opt-gemma verification/benchmark on Modal.")
    parser.add_argument("--rung", choices=tuple(RUNG_SPECS), required=True)
    parser.add_argument("--points", default="", help="Comma-separated points for compare.py (e.g. 1024x1,4096x1,8192x1,16384x1).")
    parser.add_argument("--repeats", type=int, default=0, help="Override compare.py repeats (default 1 smoke / 3 full).")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env assignments for the rung.")
    parser.add_argument("--out-name", default="", help="Override output dir name under /vol/refroot/.")
    parser.add_argument("--go", action="store_true", help="Actually launch the Modal Sandbox (default is dry-run).")
    args = parser.parse_args()

    spec = RUNG_SPECS[args.rung]
    repeats = args.repeats or 3
    points = args.points or ("1024x1,4096x1,8192x1" if args.rung == "smoke-compare" else "")
    extra_env = "\n".join(f"export {item}" for item in args.env)

    assert_kit_untouched(OPT_REPO)
    use_bundle = args.rung in ("smoke-compare", "full-compare", "measure")
    with tempfile.TemporaryDirectory() as tmp:
        head_sha = ""
        bundle_path = pathlib.Path(tmp) / "l3_head.bundle"
        tar_path = pathlib.Path(tmp) / "l3_overlay.tar.gz"
        print(f"Rung:       {args.rung} (gpu={spec['gpu']}, cpu={spec['cpu']}, timeout={spec['timeout']}s, est={spec['est_usd']})")
        print(f"Repo:       {OPT_REPO}")
        print(f"Base SHA:   {BASE_COMMIT}")
        if use_bundle:
            head_sha = build_head_bundle(OPT_REPO, bundle_path)
            print(f"Head SHA:   {head_sha} (exact git bundle, {bundle_path.stat().st_size / 1024.0:.1f} KiB)")
        else:
            present, deleted = build_overlay_tar(OPT_REPO, tar_path)
            print(f"Overlay:    {len(present)} files, {len(deleted)} deleted ({tar_path.stat().st_size / 1024.0:.1f} KiB, pure LF verified)")
            for rel in present:
                print(f"  + {rel}")
        if not args.go:
            print("DRY RUN ONLY (pass --go after explicit operator authorization to launch Modal Sandbox).")
            return 0

        import modal

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = OUT_DIR / f"{args.rung}_{stamp}.log"
        vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True, version=2)
        image = modal.Image.from_registry(HALO_IMAGE).entrypoint([])
        if use_bundle:
            image = image.add_local_file(bundle_path, "/tmp/l3_head.bundle")
        else:
            image = image.add_local_file(tar_path, "/tmp/l3_overlay.tar.gz")
        if args.rung == "profile":
            image = image.add_local_file(PROFILE_SCRIPT, "/tmp/profile_gemma4_modal.py")
        secrets = []
        if spec["needs_hf_secret"]:
            try:
                sec = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
                sec.hydrate()
                secrets = [sec]
                print("HF secret:  attached (huggingface-secret)")
            except Exception as exc:
                print(f"HF secret:  not attached ({type(exc).__name__}); using public Hub access")
        app = modal.App.lookup(APP_NAME, create_if_missing=True)
        sbx = modal.Sandbox.create(
            "sleep",
            "infinity",
            app=app,
            image=image,
            gpu=spec["gpu"],
            cpu=spec["cpu"],
            memory=spec["memory"],
            timeout=spec["timeout"],
            volumes={MOUNT: vol},
            secrets=secrets,
            workdir="/",
        )
        try:
            script = build_rung_script(args.rung, points, repeats, extra_env, use_bundle=use_bundle, head_sha=head_sha, out_name=args.out_name)
            proc = sbx.exec("bash", "-lc", script, timeout=spec["timeout"], text=True)
            err_chunks: list[str] = []
            t_err = threading.Thread(target=lambda: err_chunks.append(proc.stderr.read()), daemon=True)
            t_err.start()
            with log_path.open("w", encoding="utf-8") as lf:
                lf.write("=== STREAMED STDOUT ===\n")
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    sys.stdout.write(line)
                    sys.stdout.flush()
                t_err.join()
                rc = proc.wait()
                err = "".join(err_chunks)
                lf.write(f"\n=== RC={rc} ===\n=== STDERR ===\n{err}\n")
            print(f"Log written: {log_path} (rc={rc})", flush=True)
            return rc
        finally:
            sbx.terminate()


if __name__ == "__main__":
    raise SystemExit(main())
