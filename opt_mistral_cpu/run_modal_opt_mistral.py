"""Run official compare.py run (both Mistral Small 4 CPU rows) + cold compare.py measure in one H200 Modal sandbox."""

import io
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import time

import modal_opt_mistral_app as A

REPO = pathlib.Path(__file__).resolve().parent.parent
BASE = "2e91de0e3aab1387d608845ecc3ec119c7924775"
OUT_DIR = pathlib.Path(__file__).resolve().parent / "results" / "official_2"
ROWS = ("mistral-small-4-data-processing-cpu16", "mistral-small-4-tokenization-cpu16")
GPU = "H200"
VCPUS, MEMORY_GIB = 16, 32
TIMEOUT_S = 3000
RATE_PER_S = 0.001386 + (VCPUS / 2) * 0.00003942 + MEMORY_GIB * 0.00000667
PULL_FILES = r"\( -name '*.json' -o -name '*.log' -o -name '*.txt' \) -size -3M"
ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONWARNINGS": "ignore", "HF_HOME": "/scratch/hf"}
PROGRESS = re.compile(r"examples/s\]|it/s\]|^\s*$")


def _log(msg: str, *, err: bool = False) -> None:
    stream = sys.stderr if err else sys.stdout
    stream.write(msg + "\n")
    stream.flush()


def git_head(repo: pathlib.Path) -> str:
    return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()


def accept(results: dict, head: str) -> str:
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
        ok = (
            verdict.get("pass") is True
            and checks.get("batch_digests", {}).get("pass") is True
            and r.get("kit_modified") is False
            and r.get("head_changed_during_run") is False
            and r.get("head_commit") == head
            and r.get("head", {}).get("modified") is False
        )
        lines.append(f"[accept] {row}: {'PASS' if ok else 'FAIL'}")
    return "\n".join(lines)


def _extract_digest(line: str) -> str:
    tail = line.split("REFERENCE_RESULT ", 1)[1].strip()
    try:
        rec = json.loads(tail)
        return str(rec.get("batch_digests_sha256") or rec.get("content_sha256") or "")
    except Exception:
        if "batch_digests_sha256" in tail:
            return tail.split("batch_digests_sha256", 1)[1].strip()[:80]
        return tail[:80]


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    head = git_head(REPO)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    began = time.time()
    _log(
        f"[modal] building image & opening {GPU} + {VCPUS} vCPU + {MEMORY_GIB} GiB sandbox for HEAD {head[:12]}...",
        flush=True,
    )
    sbx = A.open_sandbox(A.build_image(str(REPO)), gpu=GPU, vcpus=VCPUS, memory_gib=MEMORY_GIB, timeout=TIMEOUT_S)
    report_lines = []
    measure_lines = []
    digests: dict[str, dict[str, str]] = {}
    blob, trc = b"", 1
    try:
        out, err, rc = A.exec_out(
            sbx,
            f"{A.GIT_SETUP} && echo HEAD=$(git rev-parse HEAD) && echo DIRTY=$(git status --porcelain | wc -l) && nproc && which gcc && gcc --version | head -n 1",
            timeout=120,
        )
        _log(f"[preflight] rc={rc}\n{out.strip()}\n{err.strip()}")
        if rc != 0 or f"HEAD={head}" not in out or "DIRTY=0" not in out:
            raise RuntimeError(f"Sandbox preflight failed: rc={rc} out={out!r} err={err!r}")

        for row in ROWS:
            script = (
                f"cd {A.REPO_MOUNT} && "
                f"python scripts/benchmarks/reference/compare.py run {row} --base {BASE} --root /scratch/ref"
            )
            _log(f"[compare.py run] {row} (t+{time.time() - began:.0f}s)...")
            out, err, rc = A.exec_out(sbx, script, timeout=1800, env=ENV)
            (OUT_DIR / f"{row}.log").write_text(out + "\n--- stderr ---\n" + err, encoding="utf-8", newline="\n")
            filtered = "\n".join(ln for ln in out.splitlines() if not PROGRESS.search(ln))
            _log(filtered[-3000:])
            report_lines.append(f"{row}: rc={rc}")
            if rc != 0:
                _log(f"[WARN] {row} rc={rc} stderr tail: {err[-600:]}", err=True)
            rep_out, rep_err, rep_rc = A.exec_out(
                sbx,
                f"cd {A.REPO_MOUNT} && python scripts/benchmarks/reference/compare.py report /scratch/ref/results/{row}",
                timeout=120,
                env=ENV,
            )
            (OUT_DIR / f"REPORT_{row}.txt").write_text(
                rep_out + ("\n" + rep_err if rep_err else ""), encoding="utf-8", newline="\n"
            )
            _log(f"[compare.py report {row}] rc={rep_rc}\n{rep_out}")

        blob, _, trc = A.exec_out(
            sbx,
            f"cd /scratch/ref/results && find . -type f {PULL_FILES} -print0 | tar -cf - --null -T -",
            timeout=300,
            text=False,
        )

        # Cold reproduce proof (compare.py measure) on head and base with fresh empty --root and HF_HOME
        out, err, rc = A.exec_out(
            sbx,
            f"rm -rf /base && mkdir -p /base && git -C {A.REPO_MOUNT} archive {BASE} | tar -x -C /base && echo BASE_EXPORTED",
            timeout=180,
        )
        _log(f"[measure base export] rc={rc} {out.strip()}")
        for side, tree in (("head", A.REPO_MOUNT), ("base", "/base")):
            for row in ROWS:
                m_env = {**ENV, "HF_HOME": f"/scratch/hf_measure_{side}_{row}"}
                script = (
                    f"rm -rf /scratch/hf_measure_{side}_{row} /scratch/mroot_{side}_{row} && "
                    f"mkdir -p /scratch/hf_measure_{side}_{row} && "
                    f"cd {tree} && s=$(date +%s) && "
                    f"python scripts/benchmarks/reference/compare.py measure {row} --root /scratch/mroot_{side}_{row} "
                    f"> /scratch/measure_{side}_{row}.log 2>&1; rc=$?; e=$(date +%s); "
                    f'echo "MEASURE side={side} row={row} rc=$rc wall_s=$((e - s))"; '
                    f"grep -E 'REFERENCE_RESULT' /scratch/measure_{side}_{row}.log | tail -n 1"
                )
                out, err, rc = A.exec_out(sbx, script, timeout=600, env=m_env)
                _log(f"[measure] {out.strip()}")
                (OUT_DIR / f"measure_{side}_{row}.log").write_text(
                    out + "\n--- stderr ---\n" + err, encoding="utf-8", newline="\n"
                )
                for ln in out.splitlines():
                    if ln.startswith("MEASURE "):
                        measure_lines.append(ln)
                    if "REFERENCE_RESULT " in ln:
                        digests.setdefault(row, {})[side] = _extract_digest(ln)
    finally:
        sbx.terminate()

    seconds = time.time() - began
    cost = seconds * RATE_PER_S
    (OUT_DIR / "SANDBOX.txt").write_text(
        f"sandbox seconds {seconds:.0f}; list cost ${cost:.2f} at ${RATE_PER_S * 3600:.2f}/h\n"
        + "\n".join(report_lines)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if trc == 0 and blob:
        with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
            archive.extractall(OUT_DIR, filter="data")

    same = {
        row: (bool(digests.get(row, {}).get("head")) and digests[row].get("base") == digests[row].get("head"))
        for row in ROWS
    }
    m_verdict = "digests match on base and head: " + "; ".join(
        f"{row}: {same[row]} ({str(digests.get(row, {}).get('head', '?'))[:20]})" for row in ROWS
    )
    (OUT_DIR / "MEASURE.txt").write_text(
        f"sandbox seconds {seconds:.0f}; list cost ${cost:.2f} at ${RATE_PER_S * 3600:.2f}/h\n"
        + "\n".join(measure_lines)
        + "\n"
        + m_verdict
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    _log("[MEASURE]\n" + (OUT_DIR / "MEASURE.txt").read_text(encoding="utf-8"))

    results = {
        row: json.loads((OUT_DIR / row / "result.json").read_text(encoding="utf-8"))
        for row in ROWS
        if (OUT_DIR / row / "result.json").is_file()
    }
    summary = accept(results, head)
    (OUT_DIR / "SUMMARY.txt").write_text(summary + "\n", encoding="utf-8", newline="\n")
    _log(f"[SUMMARY]\n{summary}")
    ok_all = "FAIL" not in summary and "NO RESULT" not in summary and all(same.values())
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
