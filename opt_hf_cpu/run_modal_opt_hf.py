"""Measure the opt-hf change with the reference kit on Modal: base commit against the committed checkout, both CPU rows,
three launches a side, on one H200 node with 16 vCPUs -- the official numbers for the manifest. A staircase: one rung per
invocation, nothing without --go, no rung skipped. The plan prints each rung's cap and worst case.
  plan    $0      read-only: the checkout is committed and clean, its kit files equal the base's, Modal is authenticated
  rung 1  ~$0     the image builds; a CPU sandbox on it prints the checkout's HEAD, dirty-file count and python version
  rung 2  ~$2     the GPU sandbox runs compare.py for both rows and hands back every result, log and recording
  rung 3  ~$1.2   the reproduce proof: compare.py measure from an empty scratch root and HF cache, on the base tree and on the
                  head, for both rows; digests must match across sides; the wall times are run.minutes
Prices are Modal's list rates read 2026-12-03 (per second: H200 $0.001386, sandbox CPU $0.00003942 a physical core, sandbox
memory $0.00000667 a GiB); the dashboard is authoritative. Costs Modal credits, never HF credits; no secret is involved.
Results: results/modal_opt_hf_<out>/<row>/result.json (+ launch logs), SUMMARY.txt. Run:
  python run_modal_opt_hf.py [--repo DIR] [--base SHA] [--gpu H200] [--out NAME] [--go --rung 1|2]
"""

import argparse
import io
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PIPE = pathlib.Path(__file__).resolve().parent
MODAL = pathlib.Path(sys.executable).with_name("modal.exe")  # the venv's CLI (not on PATH on this workstation)
ROWS = ("qwen3-4b-tokenization-cpu16", "qwen3-4b-data-processing-cpu16")
DEFAULT_REPO = str(pathlib.Path(__file__).resolve().parents[1])
DEFAULT_BASE = "2e91de0e3aab1387d608845ecc3ec119c792477"
KIT_PATHS = ("scripts/benchmarks/reference", "competition/submission.yaml")
RATE_PER_S = {"H200": 0.001386, "H100": 0.001192, "B200": 0.002081, "B300": 0.002497, "RTX 6000 PRO": 0.000942}
SANDBOX_CPU_PER_CORE_S = 0.00003942  # a physical core is 2 vCPUs
SANDBOX_MEM_PER_GIB_S = 0.00000667
VCPUS, MEMORY_GIB = 16, 32
TIMEOUT_S = 2400
EXPECTED_S = 1500
PULL_FILES = r"\( -name '*.json' -o -name '*.log' -o -name '*.txt' \) -size -3M"
ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": "ignore", "HF_HOME": "/scratch/hf"}
PROGRESS = re.compile(r"examples/s\]|it/s\]|^\s*$")
A = None  # modal_opt_hf_app, imported only once the plan's checks pass


def git(repo, *args):
    result = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return result.returncode, result.stdout.strip()


def per_second(gpu):
    return RATE_PER_S[gpu] + VCPUS / 2 * SANDBOX_CPU_PER_CORE_S + MEMORY_GIB * SANDBOX_MEM_PER_GIB_S


def plan_checks(args):
    """Read-only. Returns the problems; prints what it checked."""
    repo, problems = pathlib.Path(args.repo), []
    if not (repo / ".git").exists():
        return [f"{repo} is not a checkout"]
    _, head = git(repo, "rev-parse", "HEAD")
    _, branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    _, dirty = git(repo, "status", "--porcelain")
    _, ahead = git(repo, "rev-list", "--count", f"{args.base}..HEAD")
    _, kit_diff = git(repo, "diff", "--stat", args.base, "HEAD", "--", *KIT_PATHS)
    print(f"[plan] checkout {repo}: branch {branch}, HEAD {head[:12]}, {ahead} commit(s) past base {args.base[:12]}, "
          f"dirty files {len(dirty.splitlines())}, kit-path diff: {kit_diff or 'none'}")
    if dirty:
        problems.append(f"the checkout has {len(dirty.splitlines())} uncommitted change(s): commit first, the kit records the head commit")
    if ahead == "0":
        problems.append(f"HEAD equals the base commit: nothing is committed on {branch}")
    if kit_diff:
        problems.append(f"kit files differ from the base's: {kit_diff}")
    result = subprocess.run([str(MODAL), "profile", "list"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    profiles = [line.strip() for line in result.stdout.splitlines() if "|" in line and "---" not in line and "Profile" not in line]
    print(f"[plan] modal profile list rc={result.returncode}: {profiles or result.stdout.strip()[-200:]}")
    if result.returncode != 0:
        problems.append("the modal CLI is not authenticated (`modal setup`)")
    return problems


def rung1(repo):
    try:
        sbx = A.open_sandbox(A.build_image(str(repo)), gpu=None, vcpus=2, memory_gib=4, timeout=300)
    except Exception as ex:  # noqa: BLE001
        print(f"[error] Modal -- {type(ex).__name__}: {str(ex)[:600]}", file=sys.stderr)
        return False
    try:
        out, err, rc = A.exec_out(sbx, f"cd {A.REPO_MOUNT} && echo '--- dirty before ---' && git status --porcelain; "
                              f"echo '--- mode-only differences ---'; git diff --summary | grep -c 'mode change' ; {A.GIT_SETUP} && echo '--- after ---' && git status --porcelain && git rev-parse HEAD && python --version", timeout=120)
    finally:
        sbx.terminate()
    print(f"[rung 1] rc={rc}\n{out}{err}")
    after = out.split("--- after ---")[-1].split()
    return rc == 0 and len(after) >= 2 and after[0] == git(repo, "rev-parse", "HEAD")[1]


def rung2(repo, base, gpu, out_name):
    out_dir = PIPE / "results" / f"modal_opt_hf_{out_name}"
    try:
        out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"[abort] {out_dir} exists; choose another --out", file=sys.stderr)
        return {}
    rate, began = per_second(gpu), time.time()
    try:
        sbx = A.open_sandbox(A.build_image(str(repo)), gpu=gpu, vcpus=VCPUS, memory_gib=MEMORY_GIB, timeout=TIMEOUT_S)
    except Exception as ex:  # noqa: BLE001
        print(f"[error] Modal after {time.time() - began:.0f} s -- {type(ex).__name__}: {str(ex)[:600]}", file=sys.stderr)
        return {}
    report, blob, trc = "", b"", 1
    try:
        A.exec_out(sbx, A.GIT_SETUP, timeout=60)
        for row in ROWS:
            script = f"cd {A.REPO_MOUNT} && nproc && python scripts/benchmarks/reference/compare.py run {row} --base {base} --root /scratch/ref"
            print(f"[rung 2] compare.py run {row} ...  (t+{time.time() - began:.0f} s; nothing prints until it returns)", flush=True)
            out, err, rc = A.exec_out(sbx, script, timeout=TIMEOUT_S - 300, env=ENV)
            (out_dir / f"{row}.log").write_text(out + "\n--- stderr ---\n" + err, encoding="utf-8", newline="\n")
            print("\n".join(line for line in out.splitlines() if not PROGRESS.search(line))[-3000:], flush=True)
            report += f"{row}: rc={rc}\n"
            if rc != 0:
                print(f"[rung 2] {row} ended rc={rc}; stderr tail: {err[-600:]}", file=sys.stderr, flush=True)
        blob, _, trc = A.exec_out(sbx, f"cd /scratch/ref/results && find . -type f {PULL_FILES} -print0 | tar -cf - --null -T -", timeout=300, text=False)
    except Exception as ex:  # noqa: BLE001
        print(f"[error] Modal after {time.time() - began:.0f} s -- {type(ex).__name__}: {str(ex)[:600]}", file=sys.stderr)
    finally:
        sbx.terminate()
    seconds = time.time() - began
    (out_dir / "SANDBOX.txt").write_text(f"sandbox seconds {seconds:.0f}; list cost ${seconds * rate:.2f} at ${rate * 3600:.2f}/h\n{report}", encoding="utf-8")
    if trc == 0 and blob:
        with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
            archive.extractall(out_dir, filter="data")
    print(f"[rung 2] sandbox {seconds:.0f} s; list cost ${seconds * rate:.2f}; pulled {len(blob)} B (tar rc {trc}) -> {out_dir}")
    return {row: json.loads((out_dir / row / "result.json").read_text(encoding="utf-8")) for row in ROWS if (out_dir / row / "result.json").is_file()}


def rung3(repo, gpu, out_name):
    """Rung 3 — the manifest's reproduce proof and its timing (README, "the rest of the manifest comes from the kit's
    output"): `compare.py measure` for each row from an empty scratch root and an empty HF cache, on the base commit's tree
    and on the head's, each with its own --root; the last line of each (REFERENCE_RESULT) must carry the same batch digest on
    both sides, and its wall time is what run.minutes reports."""
    out_dir = PIPE / "results" / f"modal_opt_hf_{out_name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rate, began, lines, digests = per_second(gpu), time.time(), [], {}
    try:
        sbx = A.open_sandbox(A.build_image(str(repo)), gpu=gpu, vcpus=VCPUS, memory_gib=MEMORY_GIB, timeout=2400)
    except Exception as ex:  # noqa: BLE001
        print(f"[error] Modal -- {type(ex).__name__}: {str(ex)[:600]}", file=sys.stderr)
        return []
    try:
        A.exec_out(sbx, f"{A.GIT_SETUP} && rm -rf /base && mkdir -p /base && git -C {A.REPO_MOUNT} archive {DEFAULT_BASE} | tar -x -C /base && echo base tree ready", timeout=300)
        for side, tree in (("head", A.REPO_MOUNT), ("base", "/base")):
            for row in ROWS:
                script = (f"rm -rf /scratch/hf && mkdir -p /scratch/hf && cd {tree} && s=$(date +%s) && "
                          f"python scripts/benchmarks/reference/compare.py measure {row} --root /scratch/root_{side}_{row} "
                          f"> /scratch/measure_{side}_{row}.log 2>&1; rc=$?; e=$(date +%s); "
                          f"echo \"MEASURE side={side} row={row} rc=$rc wall_s=$((e - s))\"; "
                          f"grep -E 'REFERENCE_RESULT' /scratch/measure_{side}_{row}.log | tail -n 1 | cut -c1-700")
                out, err, rc = A.exec_out(sbx, script, timeout=900, env=ENV)
                print(f"[rung 3] {out.strip()}{err.strip()[-300:]}", flush=True)
                (out_dir / f"measure_{side}_{row}.log").write_text(out + "\n--- stderr ---\n" + err, encoding="utf-8", newline="\n")
                for line in out.splitlines():
                    if line.startswith("MEASURE"):
                        lines.append(line)
                    if "REFERENCE_RESULT" in line and "batch_digests_sha256" in line:
                        digests.setdefault(row, {})[side] = line.split("batch_digests_sha256", 1)[1].strip()[:80]
    finally:
        sbx.terminate()
    seconds = time.time() - began
    same = {row: digests[row].get("base") == digests[row].get("head") for row in digests}
    verdict = "digests match on base and head: " + ("; ".join(f"{row}: {same[row]} ({digests[row].get('head', '?')[:20]})" for row in same) or "none read")
    text = f"sandbox seconds {seconds:.0f}; list cost ${seconds * rate:.2f} at ${rate * 3600:.2f}/h\n" + "\n".join(lines) + "\n" + verdict + "\n"
    (out_dir / "MEASURE.txt").write_text(text, encoding="utf-8")
    print(text)
    return lines and len(same) == len(ROWS) and all(same.values())


def accept(results, repo, gpu):
    """Pre-registered and printed; never auto-claimed: the kit's verdict plus the run's identity."""
    head = git(repo, "rev-parse", "HEAD")[1]
    lines = []
    for row in ROWS:
        r = results.get(row)
        if not r:
            lines.append(f"[accept] {row}: NO RESULT")
            continue
        point = (r.get("points") or [{}])[0]
        checks, verdict = point.get("checks") or {}, r.get("verdict") or {}
        lines += [
            f"[accept] {row}: gain {verdict.get('gain')} | points outside noise {verdict.get('points_outside_noise')}/{verdict.get('points_measured')} | pass {verdict.get('pass')} | failed {verdict.get('failed')}",
            f"[accept] {row}: base {point.get('base_rate')} -> head {point.get('head_rate')} {r.get('unit')}/s | noise margin {point.get('noise_margin')}",
            f"[accept] {row}: batch_digests {checks.get('batch_digests', {}).get('pass')} | inputs {checks.get('inputs', {}).get('pass')} | cold_launches {checks.get('cold_launches', {}).get('pass')} | whole_launch {checks.get('whole_launch', {}).get('pass')}",
            f"[accept] {row}: head commit {r.get('head_commit')} modified={r.get('head', {}).get('modified')} | kit_modified {r.get('kit_modified')} | changed during run {r.get('head_changed_during_run')} | pinned {len(r.get('cpus_pinned') or [])} CPUs | gpu {r.get('gpu_name')}",
        ]
        lines.append(
            f"[accept] {row}: gpu recorded by the row: {r.get('gpu_name')} (CPU rows read no GPU; the sandbox held the {gpu})")
        # CPU rows never query the GPU (gpu_name is None by design), so the node's GPU is not an acceptance criterion.
        ok = (verdict.get("pass") is True and checks.get("batch_digests", {}).get("pass") is True
              and r.get("kit_modified") is False and r.get("head_changed_during_run") is False
              and r.get("head_commit") == head and r.get("head", {}).get("modified") is False)
        lines.append(f"[accept] {row}: {'PASS' if ok else 'FAIL'}")
    print("\n".join(lines))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--gpu", default="H200", choices=sorted(RATE_PER_S))
    parser.add_argument("--out", default=time.strftime("%m%d_%H%M"))
    parser.add_argument("--go", action="store_true", help="the operator's word (default: plan only)")
    parser.add_argument("--rung", type=int, choices=(1, 2, 3))
    parser.add_argument("--reaccept", action="store_true", help="no Modal: re-run accept() on results/modal_opt_hf_<out> and rewrite SUMMARY.txt")
    args = parser.parse_args(argv)
    repo, rate = pathlib.Path(args.repo), per_second(args.gpu)
    if args.reaccept:
        import modal_opt_hf_app as A  # noqa: F401  (constants only; nothing is sent)
        out_dir = PIPE / "results" / f"modal_opt_hf_{args.out}"
        results = {row: json.loads((out_dir / row / "result.json").read_text(encoding="utf-8")) for row in ROWS if (out_dir / row / "result.json").is_file()}
        text = accept(results, repo, args.gpu)
        (out_dir / "SUMMARY.txt").write_text(text + "\n", encoding="utf-8")
        return 0 if "FAIL" not in text and "NO RESULT" not in text else 1
    print(f"=== Modal opt-hf kit {'GO' if args.go else 'PLAN'} | rung {args.rung or '-'} | {args.gpu} x1 + {VCPUS} vCPUs + {MEMORY_GIB} GiB "
          f"at ${rate * 3600:.2f}/h | expected {EXPECTED_S // 60} min = ${EXPECTED_S * rate:.2f}, worst {TIMEOUT_S // 60} min = ${TIMEOUT_S * rate:.2f} ===")
    if problems := plan_checks(args):
        print("[abort] " + "; ".join(problems) + " -- nothing ran on Modal", file=sys.stderr)
        return 2
    if not args.go or not args.rung:
        print("[plan] nothing ran. --go --rung 1 builds the image and proves the checkout is inside it; --go --rung 2 measures both rows; "
              "--go --rung 3 is the reproduce proof: compare.py measure cold on the base tree and on the head for both rows (about 10 min, $1.2).")
        return 0
    global A
    import modal_opt_hf_app as A

    if args.rung == 1:
        return 0 if rung1(repo) else 1
    if args.rung == 3:
        return 0 if rung3(repo, args.gpu, args.out) else 1
    text = accept(rung2(repo, args.base, args.gpu, args.out), repo, args.gpu)
    (PIPE / "results" / f"modal_opt_hf_{args.out}" / "SUMMARY.txt").write_text(text + "\n", encoding="utf-8")
    return 0 if "FAIL" not in text and "NO RESULT" not in text else 1


if __name__ == "__main__":
    raise SystemExit(main())
