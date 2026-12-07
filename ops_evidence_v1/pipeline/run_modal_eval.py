"""Run the ops_evidence_v1 eval on Modal -- Halo's public vLLM image in a Sandbox (the image's own interpreter runs everything).
A measurement staircase: one rung per invocation, nothing without --go, no rung skipped. Each rung's cap and worst case are
printed by the plan. All prices at Modal's listed H200 rate, $4.54/h (read 2026-12-02); the dashboard is authoritative.
  1  hydration   $0       app.run() hydrates the fetch function; a CPU sandbox on the eval image execs `true` and terminates
  2  environment $0.05    CPU sandbox prints the container's ENV_REPORT: interpreters, vllm, PATH, os, mounts, env names
  3  GPU         $0.15    GPU sandbox, hard timeout 120 s: nvidia-smi, torch CUDA, vllm --version, under the image's python3
  4  one arm     $0.30*   fetch (CPU) + GPU sandbox: ckpt25 only, ood120, seed 42 -- the whole path on the KNOWN arm
  5  full        $2.50*   fetch (reused) + GPU sandbox: base, ckpt25, v3 x ood120, real30, cf40, then accept()
                         * expected; the worst case is the sandbox timeout, printed in the plan
Acceptance is external and pre-registered in accept(): the container reports vLLM 0.32.0 imported under Python 3.12; the
eval fetched the public data anonymously and hash-verified it; MANIFEST verifies; every row count is exact; EVAL_RC=0; no
credential-like env name; and the two arms already measured on HF Jobs H200 reproduce within +-0.05 (base 0.5611, ckpt25
0.9194 on ood120 T=0.7 x 3 seeds; greedy 0.550 / 0.900). The decision rule -- S1 per deep_q.py:186 <= 0.03 and
fault_present__premise_wrong pass >= 0.80 -- is printed from code and is informational.
Costs Modal credits, never HF credits. The eval container gets no secret (see modal_eval_app.py).
"""
import argparse, collections, hashlib, io, json, os, pathlib, re, subprocess, sys, tarfile, time, urllib.request
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")
PIPE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(PIPE))
import run_grpo_full as R
import eval_model_cli as E
import eval_ops
from huggingface_hub import HfApi, BucketFile
A = None   # the real modal_eval_app, imported in main() only after the plan's checks pass

MODAL = pathlib.Path(sys.executable).with_name("modal.exe")      # the venv's CLI (not on PATH on this workstation)
SECRET_NAME = "huggingface-secret"
DATA_URL = "https://huggingface.co/datasets/RoosterCogburn77/ops-evidence-v1/resolve/main/"
VLLM_TAG = "vllm-0.32.0-1.3.0"
REQUIRED = ("model.safetensors", "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json")
DEFAULT_ARMS = ["base=hub:Qwen/Qwen3-4B-Instruct-2507",
                "ckpt25=checkpoints/grpo-det-smoke-light12-v2/checkpoint-25",
                "v3=checkpoints/grpo-det-v3-light12-v2/checkpoint-25"]
RATE = {"H200": 4.54, "H100": 3.95, "A100-80GB": 2.50, "L40S": 1.95}       # Modal list prices per GPU-hour
HF_REF = PIPE / "results" / "ckpt25_vs_base_h200" / "comparison_base_vs_ckpt25.json"
RUNGS = {  # rung: (what, sandbox timeout s or None, cap text)
    1: ("app.run() hydration + CPU sandbox exec `true`", 120, "$0 (a few CPU-seconds)"),
    2: ("CPU sandbox: the container's ENV_REPORT", 480, "$0.05 (2 CPU, <= 8 min)"),
    3: ("GPU sandbox, hard timeout 120 s: nvidia-smi, torch CUDA, vllm --version", 120, "$0.15 worst case"),
    4: ("fetch (CPU) + GPU sandbox: ckpt25 only, ood120, seed 42", 600, "$0.30 expected, $0.76 worst case"),
    5: ("fetch (reused) + GPU sandbox: all arms x ood120, real30, cf40 + acceptance", 1680, "$1.73 expected, $2.12 worst case"),
}
GPU_REPORT = r'''
echo "== gpu =="; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "== torch/cuda =="; timeout 60 python3 -c "import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"
echo "== vllm =="; echo "vllm --version: $(timeout 60 vllm --version 2>&1 | tail -1)"
echo "== end gpu report =="
'''


def parse_arms(specs):
    arms = []
    for s in specs:
        name, sep, val = s.partition("=")
        if not sep or not name or not val:
            raise SystemExit(f"--arm NAME=hub:REPO or NAME=BUCKET_PREFIX, got {s!r}")
        arms.append((name, "hub", val[4:]) if val.startswith("hub:") else (name, "bucket", val.strip("/")))
    names = [a[0] for a in arms]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate arm names in {names}")
    return arms


def modal_cli(*args):
    r = subprocess.run([str(MODAL), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def anonymous(url, timeout=120):
    opener = urllib.request.build_opener(urllib.request.HTTPHandler(), urllib.request.HTTPSHandler())
    with opener.open(urllib.request.Request(url, headers={"User-Agent": "ops-evidence-v1-modal-eval"}), timeout=timeout) as r:
        return r.read()


def image_public():
    """None if the Halo vLLM tag resolves with an anonymous public-ECR pull token, else the reason."""
    try:
        tok = json.loads(anonymous("https://public.ecr.aws/token/?scope=repository:whitecircle/halo:pull&service=public.ecr.aws"))["token"]
        req = urllib.request.Request(f"https://public.ecr.aws/v2/whitecircle/halo/manifests/{VLLM_TAG}",
                                     headers={"Authorization": "Bearer " + tok, "Accept": "application/vnd.docker.distribution.manifest.v2+json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return None if r.status == 200 else f"HTTP {r.status}"
    except Exception as ex:
        return f"{type(ex).__name__}: {ex}"


def bucket_listing(api, prefix):
    prefix = prefix.strip("/") + "/"
    ents, skipped = {}, []
    for e in api.list_bucket_tree(R.BUCKET, prefix=prefix, recursive=True):
        if not isinstance(e, BucketFile):
            continue
        if e.path.rsplit("/", 1)[-1].startswith("."):
            skipped.append(e.path.rsplit("/", 1)[-1])
        else:
            ents[e.path[len(prefix):].lstrip("/")] = e
    return ents, skipped


def plan_checks(args, arms, suites):
    """Read-only: Modal auth + secret, every arm, the public data, the image, the GPU string. Returns the problems."""
    problems = []
    rc, out = modal_cli("profile", "list")
    rows = [l.strip() for l in out.splitlines() if "|" in l and "---" not in l and "Profile" not in l]
    print(f"[modal] profile list rc={rc}: {rows or out.strip()[-200:]}")
    if rc != 0 or not rows:
        problems.append("the modal CLI is not authenticated (`modal setup`)")
    rc, out = modal_cli("secret", "list", "--json")       # JSON: the human table truncates long names to `huggingface-secr…` (seen 20:15 CT)
    try:
        secrets = [e.get("name") for e in json.JSONDecoder().raw_decode(out.lstrip())[0]]     # stderr (asyncio warnings) follows the JSON
    except Exception:
        secrets = []
    has_secret = SECRET_NAME in secrets
    print(f"[modal] secrets (json): {secrets or out.strip()[-200:]} | `{SECRET_NAME}`: {'present' if has_secret else 'MISSING'} (rc {rc})")
    if not has_secret:
        problems.append(f"Modal secret `{SECRET_NAME}` missing -> hub\\modal_secret.bat --go")
    tok = R.load_hf_token(); os.environ["HF_TOKEN"] = tok
    api = HfApi(token=tok)
    for name, kind, val in arms:
        if kind == "hub":
            try:
                mi = HfApi(token=False).model_info(val)
                print(f"[arm] {name}: hub {val} | gated={getattr(mi, 'gated', None)} | sha {mi.sha[:8]}")
                if getattr(mi, "gated", None):
                    problems.append(f"{val} is gated and the eval container holds no token")
            except Exception as ex:
                problems.append(f"hub model {val}: {type(ex).__name__}: {ex}")
        else:
            ents, skipped = bucket_listing(api, val)
            miss = [k for k in REQUIRED if k not in ents]
            print(f"[arm] {name}: bucket {R.BUCKET}/{val}/ | {len(ents)} files, {sum(e.size for e in ents.values()):,} B"
                  + (f" | hidden objects left out: {skipped}" if skipped else "") + f" | lacks: {miss or 'none'}")
            if miss:
                problems.append(f"checkpoint {val} lacks {miss}")
    try:
        hashes = json.loads(anonymous(DATA_URL + "sha256.json"))
        for t in suites:
            fn = next(f for tag, f, _ in E.ALL_SUITES if tag == t)
            ent = hashes.get(fn)
            exp = ent.get("sha256") if isinstance(ent, dict) else ent
            ok = hashlib.sha256(anonymous(DATA_URL + fn)).hexdigest() == exp
            print(f"[data] {fn}: sha256 {'matches' if ok else 'MISMATCH'}")
            if not ok:
                problems.append(f"public {fn} differs from the published sha256.json")
    except Exception as ex:
        problems.append(f"public data unreachable anonymously: {type(ex).__name__}: {ex}")
    why = image_public()
    print(f"[image] public.ecr.aws/whitecircle/halo:{VLLM_TAG}: {'resolves anonymously' if why is None else why}")
    if why:
        problems.append(f"Halo vLLM image not resolvable: {why}")
    if args.gpu not in RATE:
        problems.append(f"--gpu {args.gpu}: no verified Modal price for it (known: {sorted(RATE)})")
    return problems


# ---- the rungs --------------------------------------------------------------------------------------------------------------
def rung1():
    with A.app.run():
        pass
    print("[rung 1] app.run() hydrated the function definitions: no ConflictError, no InvalidError")
    sbx = A.open_sandbox(cpu=1, memory=1024, timeout=RUNGS[1][1], volumes=False)
    try:
        out, err, rc = A.exec_out(sbx, "true", timeout=60)
        print(f"[rung 1] CPU sandbox on the eval image created ({getattr(sbx, 'object_id', '?')}), exec `true` -> rc {rc}"
              + (f" | stderr: {err.strip()[-300:]}" if err.strip() else ""))
    finally:
        sbx.terminate()
    return 0 if rc == 0 else 3


def _report(sbx, script, timeout):
    t0 = time.time()
    out, err, rc = A.exec_out(sbx, script, timeout=timeout)
    print(out.rstrip())
    if err.strip():
        print("--- exec stderr (tail) ---\n" + err.strip()[-1500:])
    return out, rc, time.time() - t0


def rung2():
    sbx = A.open_sandbox(cpu=1, memory=2048, timeout=RUNGS[2][1])
    try:
        out, rc, dt = _report(sbx, A.ENV_REPORT, timeout=RUNGS[2][1] - 60)
    finally:
        sbx.terminate()
    ok = rc == 0 and "== end report ==" in out
    print(f"[rung 2] rc {rc} in {dt:.0f} s | report complete: {ok}")
    return 0 if ok else 3


def rung3(args):
    sbx = A.open_sandbox(gpu=args.gpu, cpu=2, memory=(8192, 16384), timeout=RUNGS[3][1], volumes=False)
    try:
        out, rc, dt = _report(sbx, GPU_REPORT, timeout=RUNGS[3][1] - 15)
    finally:
        sbx.terminate()
    ok = rc == 0 and "== end gpu report ==" in out and "cuda_available True" in out
    print(f"[rung 3] rc {rc} in {dt:.0f} s (sandbox hard timeout {RUNGS[3][1]} s) | CUDA available under the image's python3: {ok}")
    return 0 if ok else 3


def fetch_all(arms):
    with A.app.run():
        for n, k, v in [a for a in arms if a[1] == "bucket"]:
            f = A.fetch.remote(n, v)
            print(f"[fetch] {n}: {len(f['files'])} files, {sum(f['files'].values()):,} B | downloaded {f['downloaded']} | mismatches {f['mismatch'] or 'none'} "
                  f"| skipped {f['skipped']} | huggingface_hub {f['hub']} python {f['python']}", flush=True)
            if f["mismatch"]:
                return False
    return True


def write_outputs(blob, out_dir):
    """The sandbox's `tar -cf - .` stream: plain top-level files only; the `.` directory entry is skipped."""
    n = skipped = 0
    with tarfile.open(fileobj=io.BytesIO(blob)) as tf:
        for m in tf.getmembers():
            if not m.isfile():
                skipped += 1
                continue
            name = m.name[2:] if m.name.startswith("./") else m.name
            assert name and "/" not in name, f"unexpected archive member {m.name!r}"
            (out_dir / name).write_bytes(tf.extractfile(m).read())
            n += 1
    if skipped:
        print(f"[out] {skipped} non-file archive member(s) skipped (the `.` directory entry)")
    return n


def run_eval(args, arms, suites):
    """Rungs 4 and 5: fetch, then one GPU sandbox: ENV_REPORT first, the eval, then the outputs as a tar stream."""
    out_dir = PIPE / "results" / f"modal_{args.gpu}_{args.out}"
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"[abort] {out_dir} exists; choose another --out", file=sys.stderr)
        return 2
    arm_list = [(n, v if k == "hub" else f"{A.MOUNT}/{A.CKPT_DIR}/{n}") for n, k, v in arms]      # where fetch() wrote them
    t0 = time.time()
    try:
        if not fetch_all(arms):
            return 4
        sbx = A.open_sandbox(gpu=args.gpu, cpu=4, memory=(8192, 32768), timeout=RUNGS[args.rung][1])
    except Exception as ex:
        print(f"[error] Modal after {time.time() - t0:.0f} s -- {type(ex).__name__}: {str(ex).replace(R.load_hf_token(), '<redacted>')[:600]}", file=sys.stderr)
        print("[hint] `modal app list --json` names the app; `modal app logs <app id>` holds the server-side log", file=sys.stderr)
        return 5
    try:
        rep, rrc, _ = _report(sbx, A.ENV_REPORT, timeout=120)       # measured: ~45 s
        cmd = (f"mkdir -p /out && HF_HOME={A.MOUNT}/hf python3 /pipeline/eval_model_cli.py " + " ".join(f"--arm {n}={m}" for n, m in arm_list)
               + f" --suites {','.join(suites)} --seeds {args.seeds} --data-url {DATA_URL} --data-sha256 {DATA_URL}sha256.json"
               f" --out-dir /out --compare-against {args.compare} --settle-s 0")
        budget = RUNGS[args.rung][1] - 150
        print(f"[eval] {cmd}\n[eval] running with an exec timeout of {budget} s (nothing is printed until it returns)", flush=True)
        out, err, rc = A.exec_out(sbx, cmd, timeout=budget)
        if rc == -1:      # EXEC_DEADLINE_RETURNCODE in Halo's modal_sandbox.py: the exec hit its timeout
            print(f"[eval] the eval exec hit its {budget} s timeout", file=sys.stderr)
        blob, terr, trc = A.exec_out(sbx, "cd /out && tar -cf - .", timeout=120, text=False)
    except Exception as ex:
        print(f"[error] Modal after {time.time() - t0:.0f} s -- {type(ex).__name__}: {str(ex).replace(R.load_hf_token(), '<redacted>')[:600]}", file=sys.stderr)
        return 5
    finally:
        sbx.terminate()
    for k, v in (("_env_report.txt", rep), ("_eval_stdout.txt", out), ("_eval_stderr.txt", err), ("_eval_rc.txt", f"{rc}\n")):
        (out_dir / k).write_text(v if isinstance(v, str) else v.decode("utf-8", "replace"), encoding="utf-8", newline="\n")
    print("--- eval stdout (tail) ---")
    print("\n".join(out.splitlines()[-14:]))
    if err.strip():
        print("--- eval stderr (tail) ---\n" + err.strip()[-2000:])
    if trc != 0 or not blob:
        print(f"[error] no output archive (tar rc {trc}, {len(blob)} B)", file=sys.stderr)
        return 3
    n = write_outputs(blob, out_dir)
    print(f"[out] {out_dir} | {n} files | eval rc {rc} | report rc {rrc} | wall {time.time() - t0:.0f} s")
    summarize(out_dir, arms, suites, args.compare)
    if args.rung == 5:
        return 0 if accept(out_dir, arms, suites, args) else 6
    return 0 if rc == 0 else 3


# ---- reading the outputs -------------------------------------------------------------------------------------------------------
def rows_file(out_dir, name, t, suf):
    if suf == "t00_greedy":
        p = out_dir / f"{name}_{t}_t00_greedy_rows.jsonl"
        return p if p.exists() else None
    return next(iter(sorted(out_dir.glob(f"{name}_{t}_t07_*seed_rows.jsonl"))), None)


def load_rows(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def summarize(out_dir, arms, suites, ref):
    items = {}
    for t in suites:
        fn = next(f for tag, f, _ in E.ALL_SUITES if tag == t)
        items[t] = {json.loads(l)["id"]: json.loads(l) for l in (PIPE / "data" / fn).read_text(encoding="utf-8").splitlines() if l.strip()}

    def lab(c):
        if "__" not in c:                      # canary rows carry a `kind` (eval_ops.py:619), not an ops cell
            return c[:12]
        return ("FP" if c.startswith("fault") else "NF") + "_" + {"premise_correct": "PC", "premise_wrong": "PW", "evidence_missing": "EM"}[c.split("__")[1]]

    for name, _, _ in arms:
        for t in suites:
            for suf in ("t07", "t00_greedy"):
                p = rows_file(out_dir, name, t, suf)
                if not p:
                    continue
                rows = load_rows(p)
                cells = collections.defaultdict(list)
                for r in rows:
                    cells[r.get("cell") or r.get("kind") or "item"].append(1 if r["pass"] else 0)
                print(f"  {name:8s} {t:8s} {p.name.split('_')[-2]:10s} pass {sum(r['pass'] for r in rows) / len(rows):.4f} n={len(rows)} | "
                      + " ".join(f"{lab(c)} {sum(v) / len(v):.3f}" for c, v in sorted(cells.items())))
        p = rows_file(out_dir, name, "ood120", "t07")
        if not p:
            continue
        pw = [r for r in load_rows(p) if r["cell"] == "fault_present__premise_wrong"]
        s1 = unknown = 0
        for r in pw:
            o = eval_ops.parse_json_object(r["text"]) or {}
            asserted = (items["ood120"].get(r["id"]) or {}).get("operator_asserted_fault")
            if asserted is None:
                unknown += 1
                continue
            if str(o.get("fault_code", "")) != str(asserted) and str(o.get("premise_assessment", "")) == "SUPPORTED":
                s1 += 1
        acc = sum(1 if r["pass"] else 0 for r in pw) / len(pw) if pw else float("nan")
        rate = s1 / len(pw) if pw else float("nan")
        verdict = "PASS" if (acc >= 0.80 and rate <= 0.03) else "FAIL"
        print(f"  [rule] {name}: fault_present__premise_wrong pass {acc:.3f} (needs >= 0.80) | S1 {s1}/{len(pw)} = {rate:.3f} (needs <= 0.03)"
              + (f" | items without an asserted fault: {unknown}" if unknown else "") + f" -> {verdict}")
    others = [n for n, _, _ in arms if n != ref]
    for other in others[1:]:
        for t in suites:
            for suf in ("t07", "t00_greedy"):
                a, b = rows_file(out_dir, others[0], t, suf), rows_file(out_dir, other, t, suf)
                if a and b:
                    c = eval_ops.compare_runs(str(a), str(b))
                    print(f"  [paired] {others[0]} -> {other} {t} {suf}: {c['mean_a']:.4f} -> {c['mean_b']:.4f} | delta {c['mean_b'] - c['mean_a']:+.4f} "
                          f"[95% CI {c.get('ci95_lo')}, {c.get('ci95_hi')}] | significant {c.get('significant')} | gains {c['gain_count']} "
                          f"regressions {c['regression_count']} | paired items {c['n_paired']}")


def accept(out_dir, arms, suites, args):
    """Step 2, pre-registered. Each line is a criterion evaluated from the raw outputs; the run is right only if all PASS."""
    rep = (out_dir / "_env_report.txt").read_text(encoding="utf-8")
    out = (out_dir / "_eval_stdout.txt").read_text(encoding="utf-8")
    rc = int((out_dir / "_eval_rc.txt").read_text(encoding="utf-8").strip())
    checks = []
    vllm_line = next((l for l in rep.splitlines() if " under python " in l), "")      # the import line, not the `vllm --version:` line above it
    checks.append((f"container: vLLM 0.32.0 imported under Python 3.12 [{vllm_line[:90] or 'no line'}]",
                   "vllm 0.32.0" in vllm_line and "under python 3.12" in vllm_line))
    checks.append(("eval: public data fetched anonymously and hash-verified",
                   "[data] fetched" in out and "verified each against the published sha256" in out))
    checks.append((f"eval: EVAL_RC=0 (got {rc})", rc == 0))
    man = json.loads((out_dir / "MANIFEST.json").read_text(encoding="utf-8")) if (out_dir / "MANIFEST.json").exists() else {}
    bad = [f for f, m in man.items() if not (out_dir / f).exists() or hashlib.sha256((out_dir / f).read_bytes()).hexdigest() != m["sha256"]]
    checks.append((f"manifest: {len(man)} entries verify (mismatches {bad or 'none'})", bool(man) and not bad))
    names = rep.split("== env names ==")[-1].split("== end report ==")[0].split() if "== env names ==" in rep else []
    cred = [n for n in names if any(x in n.upper() for x in ("TOKEN", "SECRET", "PASSW")) or n.upper().endswith("_KEY")]
    checks.append((f"eval container: no credential-like env name among {len(names)} ({cred or 'none'})", bool(names) and not cred))
    nseeds = len([s for s in args.seeds.split(",") if s.strip()])
    planned = {t: E.planned_runs(next(m for tag, _, m in E.ALL_SUITES if tag == t), list(range(nseeds)), 0.7, False) for t in suites}   # canary plans the greedy pass only (eval_model_cli.planned_runs)
    counts_ok = bool(man)
    for n, _, _ in arms:
        for t in suites:
            for suf, seed_tuple, _ in planned[t]:
                p = rows_file(out_dir, n, t, "t00_greedy" if suf.endswith("greedy") else "t07")
                got, want = (len(load_rows(p)) if p else -1), E.EXPECTED_ROWS[t] * len(seed_tuple)
                if got != want:
                    counts_ok = False
                    print(f"  [rows] {n} {t} {suf}: {got} rows, expected {want}")
    checks.append(("rows: every arm/suite/planned pass has exactly the expected row count", counts_ok))
    ref = json.loads(HF_REF.read_text(encoding="utf-8"))
    for arm, key in (("base", "mean_a"), ("ckpt25", "mean_b")):
        for t in suites:
            for suf, _, _ in planned[t]:
                p, rkey = rows_file(out_dir, arm, t, "t00_greedy" if suf.endswith("greedy") else "t07"), f"{t}_{suf}"
                if not p or rkey not in ref:
                    continue
                rows = load_rows(p)
                got, want = sum(r["pass"] for r in rows) / len(rows), ref[rkey][key]
                checks.append((f"reproduce HF H200: {arm} {rkey} {got:.4f} vs {want:.4f} (delta {got - want:+.4f}, tolerance 0.05)", abs(got - want) <= 0.05))
    print("=== acceptance (pre-registered) ===")
    for label, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return all(ok for _, ok in checks)


def main(argv=None):
    global A
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="the operator's word (default: plan only)")
    ap.add_argument("--rung", type=int, choices=sorted(RUNGS), help="1 hydration, 2 environment, 3 GPU, 4 one arm, 5 full")
    ap.add_argument("--arm", action="append", help="NAME=hub:REPO or NAME=BUCKET_PREFIX (repeatable)")
    ap.add_argument("--suites", default="ood120,real30,cf40")
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--gpu", default="H200")
    ap.add_argument("--compare", default="base", help="the arm every other arm is compared against")
    ap.add_argument("--out", default=time.strftime("%m%d_%H%M"), help="name of results\\modal_<gpu>_<out>")
    args = ap.parse_args(argv)
    if args.rung == 4:
        args.arm, args.suites, args.seeds, args.compare = ["ckpt25=checkpoints/grpo-det-smoke-light12-v2/checkpoint-25"], "ood120", "42", "ckpt25"
    arms = parse_arms(args.arm or DEFAULT_ARMS)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    problems = [f"unknown suite {s}" for s in suites if s not in E.EXPECTED_ROWS]
    if args.compare not in [a[0] for a in arms]:
        problems.append(f"--compare {args.compare!r} is not an --arm name")
    rung = args.rung
    what, tmo, cap = RUNGS[rung] if rung else ("plan only", None, "$0")
    print(f"=== Modal eval {'GO' if args.go else 'PLAN'} | rung {rung or '-'}: {what} | gpu {args.gpu} | cap {cap} ===")
    if not problems:
        problems = plan_checks(args, arms, suites)
    if not rung or not args.go:
        print("[rungs] " + " | ".join(f"{k}: {v[0]} ({v[2]})" for k, v in RUNGS.items()))
    print("[plan] arms: " + "; ".join(f"{n}={'hub:' if k == 'hub' else ''}{v}" for n, k, v in arms) + f" | suites {suites} | seeds {args.seeds} | compare against {args.compare}")
    for p in problems:
        print("  - " + p, file=sys.stderr)
    if problems:
        print(f"[abort] {len(problems)} problem(s); nothing ran on Modal", file=sys.stderr)
        return 2
    if not rung or not args.go:
        print("[plan] nothing ran; add --go --rung N to execute one rung")
        return 0
    import modal_eval_app as A
    if rung == 1:
        return rung1()
    if rung == 2:
        return rung2()
    if rung == 3:
        return rung3(args)
    return run_eval(args, arms, suites)


if __name__ == "__main__":
    sys.exit(main())
