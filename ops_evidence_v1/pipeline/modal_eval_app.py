"""The Modal app for the ops_evidence_v1 eval.
  fetch()   - a Modal function on Modal's own slim image (its Python is chosen to match this client): copies a checkpoint
              prefix out of the private HF bucket into <MOUNT>/<CKPT_DIR>/<name>; hidden objects left out; sizes verified.
  evaluate  - NOT a function. Halo's image carries its own Python (3.12.3) and this workstation has only 3.14, and a Modal
              function must run on the client's Python series (modal/_image.py:185 and :2424 -- the ConflictError of the
              second and third live runs). Halo runs its images on Modal through a Sandbox and exec
              (halo/environments/sandbox/modal_sandbox.py:220 and :226-235); so does this module: open_sandbox() +
              exec_out() run every command with the image's own interpreter.
Measured, not assumed: Sandbox.create signature at modal/sandbox/_sandbox.py:189-225 (timeout defaults to 300 s; no
ephemeral_disk parameter; cpu/memory take (request, limit) tuples; volumes mounts the Volume; network open by default).
"""
import os, pathlib
import modal

BUCKET = "RoosterCogburn77/halo-runs"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
PIPE = pathlib.Path(__file__).resolve().parent
MOUNT = "/vol"        # the ONE mount point of the Volume
CKPT_DIR = "ckpt"     # Volume-relative directory that holds <CKPT_DIR>/<arm>/...
APP_NAME = "ops-evidence-eval"

app = modal.App(APP_NAME)
VOL = modal.Volume.from_name("ops-evidence-ckpt", create_if_missing=True, version=2)
SECRET = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
FETCH_IMAGE = modal.Image.debian_slim().pip_install("huggingface_hub==2.5.0")
EVAL_IMAGE = (modal.Image.from_registry(VLLM_IMAGE)
              .entrypoint([])      # the image's ENTRYPOINT is `vllm serve` (its config on public ECR); a sandbox must not serve
              .add_local_file(PIPE / "eval_model_cli.py", "/pipeline/eval_model_cli.py")
              .add_local_file(PIPE / "eval_ops.py", "/pipeline/eval_ops.py"))

# The environment report every sandbox rung prints FIRST: the container's own account of itself.
ENV_REPORT = r'''
echo "== python =="; for p in python python3 /usr/bin/python3 /usr/local/bin/python3; do printf "%-22s" "$p"; if command -v "$p" >/dev/null 2>&1; then "$p" --version 2>&1; else echo "(absent)"; fi; done
echo "== vllm =="; V="$(command -v vllm)"; echo "which vllm: ${V:-(absent)}"
if [ -n "$V" ]; then echo "shebang: $(head -1 "$V")"; echo "vllm --version: $(timeout 120 vllm --version 2>&1 | tail -1)"; fi
echo "== vllm import under the image python3 =="; timeout 120 python3 -c "import vllm, sys; print('vllm', vllm.__version__, 'under python', sys.version.split()[0], sys.executable)" 2>&1 | tail -1
echo "== torch/cuda =="; timeout 120 python3 -c "import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')" 2>&1 | tail -1
echo "== path =="; echo "$PATH"; echo "== os =="; head -2 /etc/os-release
echo "== gpu =="; if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; else echo "(no nvidia-smi)"; fi
echo "== disk =="; df -h / /tmp 2>/dev/null
echo "== mounts =="; ls -la /vol 2>/dev/null | head -8; ls /vol/ckpt 2>/dev/null
echo "== eval files =="; ls -la /pipeline
echo "== env names =="; env | cut -d= -f1 | sort | tr '\n' ' '; echo
echo "== end report =="
'''


@app.function(image=FETCH_IMAGE, secrets=[SECRET], volumes={MOUNT: VOL}, timeout=2400, cpu=2, memory=4096)
def fetch(name: str, prefix: str) -> dict:
    """Bucket -> Volume. Returns {files: {name: size}, downloaded: n, mismatch: [...], skipped: [...], hub, python}."""
    import os, pathlib, sys
    import huggingface_hub
    from huggingface_hub import HfApi, BucketFile
    tok = os.environ["HF_TOKEN"]
    api = HfApi(token=tok)
    prefix = prefix.strip("/") + "/"
    ents, skipped = {}, []
    for e in api.list_bucket_tree(BUCKET, prefix=prefix, recursive=True):
        if not isinstance(e, BucketFile):
            continue
        if e.path.rsplit("/", 1)[-1].startswith("."):
            skipped.append(e.path.rsplit("/", 1)[-1])
        else:
            ents[e.path[len(prefix):].lstrip("/")] = e
    assert "model.safetensors" in ents and "config.json" in ents, f"{prefix} is not a checkpoint: {sorted(ents)}"
    dst = pathlib.Path(MOUNT) / CKPT_DIR / name
    dst.mkdir(parents=True, exist_ok=True)      # the SDK creates parents too; explicit here
    need = [(e, str(dst / k)) for k, e in sorted(ents.items()) if not (dst / k).is_file() or (dst / k).stat().st_size != e.size]
    if need:
        api.download_bucket_files(BUCKET, need, raise_on_missing_files=True, token=tok)
    bad = [k for k, e in ents.items() if not (dst / k).is_file() or (dst / k).stat().st_size != e.size]
    VOL.commit()
    return {"files": {k: e.size for k, e in ents.items()}, "downloaded": len(need), "mismatch": bad, "skipped": skipped,
            "hub": huggingface_hub.__version__, "python": sys.version.split()[0]}


def open_sandbox(gpu=None, cpu=2, memory=(4096, 16384), timeout=600, volumes=True):
    """A sandbox on the eval image. `sleep infinity` as the CMD keeps it alive; every command is an exec under the image's
    own interpreter. No secret is attached here or in exec_out(): the eval container never holds a credential."""
    return modal.Sandbox.create(
        "sleep", "infinity", app=modal.App.lookup(APP_NAME, create_if_missing=True), image=EVAL_IMAGE,
        gpu=gpu, cpu=cpu, memory=memory, timeout=timeout, volumes={MOUNT: VOL} if volumes else {}, workdir="/")


def exec_out(sbx, cmd: str, timeout=600, env=None, text=True):
    """`bash -lc cmd` in the sandbox -> (stdout, stderr, returncode). returncode -1 means the exec hit its timeout."""
    p = sbx.exec("bash", "-lc", cmd, timeout=timeout, env=env, text=text)
    out, err = p.stdout.read(), p.stderr.read()
    return out, err, p.wait()
