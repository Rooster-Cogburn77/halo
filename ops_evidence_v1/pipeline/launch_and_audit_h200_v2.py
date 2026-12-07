import os, pathlib, re, subprocess, sys

PIPE = pathlib.Path(__file__).resolve().parent
HF_EXE = os.environ.get("HF_EXE", "hf")
ENV_FILE = pathlib.Path(os.environ.get("HALO_ENV") or (pathlib.Path(__file__).resolve().parents[2] / ".env"))
BUCKET = "hf://buckets/RoosterCogburn77/halo-runs"
AUDIT_PY = PIPE / "recover_audit_h200.py"

print("=== 0. Stop orphaned Colab session halo-eval-sft & verify 0 active ===", flush=True)
subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "colab", "stop", "-s", "halo-eval-sft"], check=False)
for sub in ("sessions", "usage"):
    p = subprocess.run(["wsl.exe", "-d", "Ubuntu", "--", "colab", sub], capture_output=True, text=True)
    print(f"[colab {sub}] rc={p.returncode}\n{p.stdout.strip()}", flush=True)

# Patch recover_audit_h200.py so JOB_ID accepts CLI arg (zero guessing) and compile-check both scripts
txt = AUDIT_PY.read_text(encoding="utf-8")
txt = txt.replace('JOB_ID = "6b0f96676c5d61fff194f714"', 'JOB_ID = sys.argv[1] if len(sys.argv) > 1 else "6b0f96676c5d61fff194f714"')
txt = txt.replace('"eval_h200_run1.log"', 'f"eval_h200_{JOB_ID[:8]}.log"')
AUDIT_PY.write_text(txt, encoding="utf-8", newline="\n")
subprocess.run([sys.executable, "-m", "py_compile", str(AUDIT_PY), str(PIPE / "h200_eval_driver.py")], check=True)
subprocess.run([sys.executable, str(PIPE / "eval_ops.py"), "test"], check=True)
print("[gate-1] py_compile + eval_ops.py test PASSED", flush=True)

tok = os.environ.get("HF_TOKEN", "")
if not tok and ENV_FILE.exists():
    for ln in ENV_FILE.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln.startswith("HF_TOKEN="):
            tok = ln.split("=", 1)[1].strip().strip('"').strip("'")
            break
if not tok:
    from huggingface_hub import get_token
    tok = get_token() or ""
assert tok.startswith("hf_"), "HF_TOKEN missing"
env = os.environ.copy()
env["HF_TOKEN"] = tok

print("=== 1. Submit HF Jobs 1x h200 on verified vllm-0.32.0-1.3.0 image ===", flush=True)
cmd = [
    HF_EXE, "jobs", "run", "--detach",
    "--name", "ops-eval-sft-h200-v2",
    "--flavor", "h200",
    "--timeout", "45m",
    "-e", "HF_HOME=/outputs/hf",
    "-v", f"{PIPE}:/pipeline:ro",
    "-v", f"{BUCKET}:/outputs",
    "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0", "--",
    "python3", "/pipeline/h200_eval_driver.py",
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
print(f"[submitted] job_id={job_id} url=https://huggingface.co/jobs/RoosterCogburn77/{job_id}", flush=True)

rc = subprocess.run([sys.executable, str(AUDIT_PY), job_id], env=env).returncode
sys.exit(rc)