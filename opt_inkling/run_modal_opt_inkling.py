#!/usr/bin/env python3
"""Modal Sandbox runner for L3 (opt-inkling) CPU gate, GPU parity, and reference compare.py.

Uses modal.Sandbox + public.ecr.aws/whitecircle/halo:hopper-1.3.0 (Python 3.12 inside the image,
bypassing workstation Python 3.14 Function version conflicts), caches upstream Halo git history
at exact commit 2e91de0e3aab1387d608845ecc3ec119c7924775 plus HF weights/datasets on a persistent
Modal Volume, and overlays only our local opt-inkling changes (~35 KB pure LF).

Dry-run by default: pass --go to launch a Modal Sandbox.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import threading

OPT_REPO = pathlib.Path(r"C:\Users\bmoor\src\halo-opt-inkling")
COMP_ROOT = pathlib.Path(r"C:\Users\bmoor\Local_AI\halo-competition")
OUT_DIR = COMP_ROOT / "results_opt_inkling"
BASE_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
UPSTREAM_REPO_URL = "https://github.com/whitecircle/halo.git"
HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
APP_NAME = "halo-opt-inkling"
VOL_NAME = "halo-opt-inkling-cache"
MOUNT = "/vol"

RUNG_SPECS = {
    "cpu-gate": {
        "gpu": None,
        "cpu": 4,
        "memory": (8192, 16384),
        "timeout": 900,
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
        "gpu": "H200",
        "cpu": 8,
        "memory": 131072,
        "timeout": 900,
        "est_usd": "~$0.75 (hard cap $1.30)",
        "needs_hf_secret": True,
    },
    "smoke-compare": {
        "gpu": "H200",
        "cpu": 8,
        "memory": 131072,
        "timeout": 5400,
        "est_usd": "~$3-$4",
        "needs_hf_secret": True,
    },
    "measure": {
        "gpu": "H200",
        "cpu": 8,
        "memory": 131072,
        "timeout": 1800,
        "est_usd": "~$0.45",
        "needs_hf_secret": True,
    },
    "full-compare": {
        "gpu": "H200",
        "cpu": 8,
        "memory": 131072,
        "timeout": 18000,
        "est_usd": "~$16-$19",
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


def build_head_bundle(repo: pathlib.Path, out_bundle: pathlib.Path, *, allow_dirty: bool = False) -> str:
    dirty = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
    if dirty and not allow_dirty:
        raise SystemExit(f"full-compare requires a clean local commit; uncommitted changes:\n{dirty}")
    head_sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    subprocess.check_call(["git", "-C", str(repo), "bundle", "create", str(out_bundle), f"{BASE_COMMIT}..HEAD"])
    return head_sha


def build_setup_script(use_bundle: bool = False, head_sha: str = "") -> str:
    return f"""set -euo pipefail
export NVIDIA_VISIBLE_DEVICES=all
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
git checkout -b opt-inkling
git rev-parse HEAD""" if use_bundle else f"""git checkout --detach {BASE_COMMIT}
git checkout -b opt-inkling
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
export PYTHONPATH=/work/halo
echo "== ruff check =="
ruff check halo/kernels/inkling2_residual.py halo/models/families/inkling2.py halo/kernels/grouped_mm.py \
  halo/model_loading/liger/cross_entropy.py halo/model_loading/liger/family_specs.py \
  halo/models/attention/inkling2_relative_flex.py halo/kernels/fused_glu.py \
  halo/distributed/expert_parallel/families/inkling2.py \
  tests/cpu/kernels/test_grouped_mm_backward.py tests/gpu/models/test_inkling2_opt_parity.py \
  tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/model_loading/test_liger_head_transform.py tests/gpu/manifest.py
echo "== ruff format --check =="
ruff format --check halo/kernels/inkling2_residual.py halo/models/families/inkling2.py halo/kernels/grouped_mm.py \
  halo/model_loading/liger/cross_entropy.py halo/model_loading/liger/family_specs.py \
  halo/models/attention/inkling2_relative_flex.py halo/kernels/fused_glu.py \
  halo/distributed/expert_parallel/families/inkling2.py \
  tests/cpu/kernels/test_grouped_mm_backward.py tests/gpu/models/test_inkling2_opt_parity.py \
  tests/cpu/model_loading/test_liger_family_coverage.py tests/cpu/model_loading/test_liger_head_transform.py tests/gpu/manifest.py
echo "== docs check_links =="
bash scripts/docs/check_links.sh
echo "== pytest cpu conventions + inkling2 + kernels + liger =="
pytest -q -n 4 --ignore=tests/cpu/model_loading/test_full_weights_on_every_rank.py \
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
  tests/cpu/conventions/ \
  tests/cpu/models/test_inkling2_loop.py \
  tests/cpu/models/test_inkling2_loop_stock_parity.py \
  tests/cpu/models/test_inkling2_block_residual_patch.py \
  tests/cpu/models/test_inkling2_relative_flex.py \
  tests/cpu/models/test_head_transform.py \
  tests/cpu/kernels/test_grouped_mm_backward.py \
  tests/cpu/kernels/test_clamped_glu_variants.py \
  tests/cpu/model_loading/
echo "== canonical dataset packing check =="
python3 - <<'PY'
import pathlib, datasets
for s in (4096, 16384, 32768):
    p = pathlib.Path(f"/vol/refroot/data/inkling2-mini-sft-lora-1gpu/s{s}/halo")
    if not p.exists():
        print(f"s{s}: not cached")
        continue
    dd = datasets.load_from_disk(str(p))
    tr = dd["train"]
    lens = [len(tr[i]["input_ids"]) for i in range(min(len(tr), 16))]
    masks = [min(tr[i]["attention_mask"]) for i in range(min(len(tr), 16))]
    print(f"s{s}: splits={list(dd.keys())} train_rows={len(tr)} cols={tr.column_names} len_min_max=({min(lens)},{max(lens)}) mask_min={min(masks)} first5_ids={tr[0]['input_ids'][:5]} last5_ids={tr[0]['input_ids'][-5:]}")
PY
"""
        return setup + "\n" + body
    if rung == "gpu-parity":
        body = f"""set -euo pipefail
cd /work/halo
export PYTHONPATH=/work/halo
{extra_env}
echo "== test_inkling2_opt_parity =="
python3 tests/gpu/models/test_inkling2_opt_parity.py
echo "== test_inkling2_block_residual =="
python3 tests/gpu/models/test_inkling2_block_residual.py
echo "== test_inkling2_relative_flex =="
python3 tests/gpu/models/test_inkling2_relative_flex.py
echo "== test_fused_glu =="
python3 tests/gpu/kernels/test_fused_glu.py
echo "== test_liger_family_kernels =="
python3 tests/gpu/kernels/test_liger_family_kernels.py
echo "== ruff check + format (patched files) =="
ruff check halo/kernels/inkling2_residual.py tests/gpu/models/test_inkling2_opt_parity.py
ruff format --check halo/kernels/inkling2_residual.py tests/gpu/models/test_inkling2_opt_parity.py
"""
        return setup + "\n" + body
    if rung == "measure":
        pt = points or "8192x1"
        body = f"""set -euo pipefail
export PYTHONPATH=/work/halo
{extra_env}
run_cold() {{
  local side="$1" tree="$2"
  local root="/tmp/cold_${{side}}_root" hf="/tmp/cold_${{side}}_hf"
  rm -rf "$root" "$hf"
  mkdir -p "$root" "$hf"
  echo "=== COLD MEASURE $side ($tree) point={pt} ==="
  local t0 t1
  t0=$(date +%s)
  (cd "$tree" && HF_HOME="$hf" HALO_DATA_ROOT="$root/halo_data" TRITON_CACHE_DIR="$root/triton" TORCHINDUCTOR_CACHE_DIR="$root/inductor" PYTHONPATH="$tree" \
    python3 scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point {pt} --root "$root")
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
    if rung == "profile":
        body = f"""set -euo pipefail
cd /work/halo
export PYTHONPATH=/work/halo
{extra_env}
python3 /tmp/profile_inkling2_modal.py {BASE_COMMIT} {MOUNT}/refroot
"""
        return setup + "\n" + body
    pts_arg = f"--points {points}" if points else ""
    out_dir = (
        f"{MOUNT}/refroot/{out_name}"
        if out_name
        else f"{MOUNT}/refroot/smoke_inkling2_w2"
        if rung == "smoke-compare"
        else f"{MOUNT}/refroot/results/inkling2-mini-sft-lora-1gpu"
    )
    body = f"""set -euo pipefail
cd /work/halo
export PYTHONPATH=/work/halo
{extra_env}
{"HEAD_SHA=$(git rev-parse HEAD)" if use_bundle else """git config user.name "opt-inkling-local"
git config user.email "opt-inkling@local"
git add -A
GIT_AUTHOR_DATE="2026-12-01T00:00:00Z" GIT_COMMITTER_DATE="2026-12-01T00:00:00Z" git commit -m "opt-inkling candidate" --no-verify
HEAD_SHA=$(git rev-parse HEAD)"""}
echo "== compare.py run inkling2-mini-sft-lora-1gpu base={BASE_COMMIT} head=$HEAD_SHA repeats={repeats} points={points or 'ALL'} =="
RUN_RC=0
python3 scripts/benchmarks/reference/compare.py run \
  inkling2-mini-sft-lora-1gpu \
  --base {BASE_COMMIT} \
  --repeats {repeats} \
  --root {MOUNT}/refroot \
  --out {out_dir} \
  {pts_arg} || RUN_RC=$?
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
    parser = argparse.ArgumentParser(description="Run L3 opt-inkling verification/benchmark on Modal.")
    parser.add_argument("--rung", choices=tuple(RUNG_SPECS), required=True)
    parser.add_argument("--points", default="", help="Comma-separated points for compare.py (e.g. 1024x1,4096x1,8192x1,16384x1).")
    parser.add_argument("--repeats", type=int, default=0, help="Override compare.py repeats (default 1 smoke / 3 full).")
    parser.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env assignments for the rung.")
    parser.add_argument("--out-name", default="", help="Override output dir name under /vol/refroot/.")
    parser.add_argument("--go", action="store_true", help="Actually launch the Modal Sandbox (default is dry-run).")
    args = parser.parse_args()

    spec = RUNG_SPECS[args.rung]
    repeats = args.repeats or 3
    points = args.points or ("4096x1,16384x1,32768x1" if args.rung == "smoke-compare" else "")
    extra_env = "\n".join(f"export {item}" for item in args.env)

    use_bundle = args.rung in ("full-compare", "measure")
    with tempfile.TemporaryDirectory() as tmp:
        head_sha = ""
        bundle_path = pathlib.Path(tmp) / "l3_head.bundle"
        tar_path = pathlib.Path(tmp) / "l3_overlay.tar.gz"
        print(f"Rung:       {args.rung} (gpu={spec['gpu']}, cpu={spec['cpu']}, timeout={spec['timeout']}s, est={spec['est_usd']})")
        print(f"Repo:       {OPT_REPO}")
        print(f"Base SHA:   {BASE_COMMIT}")
        if use_bundle:
            head_sha = build_head_bundle(OPT_REPO, bundle_path, allow_dirty=(args.rung == "measure"))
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
            image = image.add_local_file(COMP_ROOT / "scripts" / "profile_inkling2_modal.py", "/tmp/profile_inkling2_modal.py")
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
