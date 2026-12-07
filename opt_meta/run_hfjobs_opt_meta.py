"""opt-meta on HF Jobs: the official 3-repeat full-compare and cold measure for
muse-glimmer-30b-sft-lora-1gpu, on one h200.

Why a second harness: Modal ran out of credits mid-compare on 2026-12-06 (53 of 60 launches,
killed with rc=137), and resuming those recordings on another provider would make the official
verdict a two-host measurement. This submits the whole benchmark as one job on one host.

    python run_hfjobs_opt_meta.py submit           # dry-run: lane checks, bundle, spec - nothing uploaded
    python run_hfjobs_opt_meta.py submit --go      # bucket (created if missing), bundle upload, the job
    python run_hfjobs_opt_meta.py status           # the lane's job and its last log lines
    python run_hfjobs_opt_meta.py logs [--tail N]
    python run_hfjobs_opt_meta.py pull [--into D]  # results and logs from the bucket, sizes checked
    python run_hfjobs_opt_meta.py cancel

The lane's invariants (halo-competition/ROADMAP.md): the job keeps HF_HOME and every result on
its own disk and pushes through ``HfApi.sync_bucket`` with a per-file size check; the timeout is
one integer of seconds. The token is the stored login (``huggingface_hub.get_token``) or
``$HF_TOKEN``; it reaches the job as a secret and is never printed.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, get_token
from huggingface_hub.errors import BucketNotFoundError

HERE = Path(__file__).resolve().parent
REPO = Path(os.environ.get("OPT_META_REPO", Path(__file__).resolve().parents[1]))
JOB_SCRIPT = HERE / "job_compare_hf.sh"
STATE = HERE / "last_job.json"
ROW_ID = "muse-glimmer-30b-sft-lora-1gpu"
BASE_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
HEAD_COMMIT = "d3cbc5f9a88787bc99021ef0576645de6302a26d"
KIT_PREFIX = "scripts/benchmarks/reference/"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
FLAVOR = "h200"
# One integer of seconds, with room: Modal ran 3 h 49 m for 53 of the 60 launches; the cold measure
# downloads the release twice more.
TIMEOUT_SECONDS = 21_600
DEFAULT_BUCKET = "RoosterCogburn77/halo-opt-meta"
PREFIX = f"compare_{HEAD_COMMIT[:8]}"
JOB_NAME = f"opt-meta-compare-{HEAD_COMMIT[:8]}"
LABELS = {"lane": "opt-meta", "head": HEAD_COMMIT[:8]}
MARKERS = (
    "JOB_START",
    "SOURCE_OK",
    "CODE_READY",
    "COMPARE_START",
    "[compare]",
    "COMPARE_RC",
    "COLD_WALL",
    "BUCKET_PUSH",
    "JOB_DONE",
    "JOB_END",
    "PROGRESS",
    "Traceback",
    "Error",
)
# The shared ledger (halo-competition/BUDGET_LEDGER.json) prices every HF Job before it starts and
# holds the worst case while it runs; nothing is submitted while the floor would go negative.
COMP = HERE.parent
PROVIDER = "hf_jobs"
RESERVATION = "opt-meta-official-hf"
SEAT = "QWEN"
TRACK = "opt-meta"
ACTIVE_STAGES = ("SCHEDULING", "RUNNING")
TERMINAL_STAGES = ("COMPLETED", "ERROR", "FAILED", "CANCELED", "CANCELLED", "DELETED", "STOPPED")

sys.path.insert(0, str(COMP))

try:
    import budget_guard  # noqa: E402 — the shared credit ledger, one folder up in the competition directory
except ModuleNotFoundError:
    # A checkout without the team's workspace has no ledger: nothing is priced, reserved or released,
    # and the job itself is unchanged.
    budget_guard = types.ModuleType("budget_guard")
    budget_guard.BudgetExceededError = RuntimeError

    def _no_ledger(function, *args, **kwargs):
        print(f"ledger: budget_guard not found beside this folder; {function} skipped")
        return {"entry": {"worst_case_usd": None}, "headroom_after": {"effective": None}, "released": False}

    def _no_preflight(*args, **kwargs):
        print("ledger: budget_guard not found beside this folder; preflight_check skipped")
        return None, {"effective": None}, None

    budget_guard.preflight_check = _no_preflight
    budget_guard.reserve = _no_ledger
    budget_guard.release = _no_ledger


def _git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(REPO), *args], text=True, encoding="utf-8").strip()


def check_lane() -> dict:
    """The commit under measurement is exactly what the job will run: the head is checked out, the tree
    is clean, the base is its ancestor and the kit is untouched."""
    head = _git("rev-parse", "HEAD")
    if head != HEAD_COMMIT:
        raise SystemExit(f"REFUSED: {REPO} is at {head}, not the measured head {HEAD_COMMIT}")
    dirty = _git("status", "--porcelain", "-uall")
    if dirty:
        raise SystemExit(f"REFUSED: uncommitted changes in {REPO}:\n{dirty}")
    subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", BASE_COMMIT, HEAD_COMMIT], check=True)
    kit = _git("diff", "--name-only", BASE_COMMIT, HEAD_COMMIT, "--", KIT_PREFIX)
    if kit:
        raise SystemExit(f"REFUSED: kit_modified must be false; changed under {KIT_PREFIX}:\n{kit}")
    return {"head": head, "base": BASE_COMMIT, "kit_modified": False, "tree": "clean"}


def build_bundle(path: Path) -> int:
    """One bundle with the whole history: base and head leave from the same object store, and the job
    needs neither GitHub nor git credentials."""
    path.unlink(missing_ok=True)
    subprocess.run(["git", "-C", str(REPO), "bundle", "create", str(path), "HEAD"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(REPO), "bundle", "verify", str(path)], check=True, capture_output=True)
    return path.stat().st_size


def job_script() -> str:
    raw = JOB_SCRIPT.read_bytes()
    if b"\r" in raw:
        raise SystemExit(f"REFUSED: {JOB_SCRIPT.name} carries CR bytes; bash on the job would choke")
    return raw.decode("utf-8")


def bash_syntax(script: str) -> str:
    """`bash -n` through Git for Windows when it is installed; otherwise says so."""
    for bash in (r"C:\Program Files\Git\bin\bash.exe", "bash"):
        try:
            done = subprocess.run([bash, "-n"], input=script, text=True, capture_output=True, encoding="utf-8")
        except OSError:
            continue
        return "ok" if done.returncode == 0 else f"FAILED: {done.stderr.strip()[:400]}"
    return "skipped (no bash found)"


def build_spec(bucket: str) -> dict:
    return {
        "image": IMAGE,
        "command": ["bash", "-lc", job_script()],
        "flavor": FLAVOR,
        "timeout": TIMEOUT_SECONDS,
        "name": JOB_NAME,
        "labels": LABELS,
        "env": {"OPT_META_BUCKET": bucket, "OPT_META_PREFIX": PREFIX},
        "secrets": ["HF_TOKEN"],
        "volumes": None,
    }


def _api():
    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit("no hub token: run `hf auth login` or set HF_TOKEN")
    return HfApi(token=token), token


def _local_sizes(root: Path) -> dict[str, int]:
    return {p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()}


def _remote_sizes(api, bucket: str, prefix: str) -> dict[str, int]:
    head, out = prefix.strip("/") + "/", {}
    for item in api.list_bucket_tree(bucket, prefix=prefix.strip("/"), recursive=True):
        if getattr(item, "type", "") == "file":
            full = str(getattr(item, "path", "")).lstrip("/")
            if full.startswith(head):
                out[full[len(head) :]] = int(getattr(item, "size", -1))
    return out


def sync_verified(api, bucket: str, local: Path, prefix: str, *, up: bool, strict: bool = True) -> dict:
    """sync_bucket one way, then every file's size on the other side; a mismatch raises unless the caller
    is reading a folder the job may still be writing to."""
    if up:
        api.sync_bucket(str(local), f"hf://buckets/{bucket}/{prefix}", quiet=True)
        here, there = _local_sizes(local), _remote_sizes(api, bucket, prefix)
    else:
        local.mkdir(parents=True, exist_ok=True)
        api.sync_bucket(f"hf://buckets/{bucket}/{prefix}", str(local), quiet=True)
        here, there = _remote_sizes(api, bucket, prefix), _local_sizes(local)
    wrong = sorted(name for name, size in here.items() if there.get(name) != size)
    report = {"prefix": prefix, "files": len(here), "bytes": sum(here.values()), "mismatch": wrong[:20]}
    if wrong and strict:
        raise SystemExit(f"REFUSED: bucket size mismatch under {prefix}: {wrong[:20]}")
    return report


def ensure_bucket(api, bucket: str) -> str:
    try:
        api.bucket_info(bucket)
        return "exists"
    except BucketNotFoundError:
        api.create_bucket(bucket, private=True)
        return "created"


def _state() -> dict:
    if not STATE.is_file():
        raise SystemExit(f"no job on record ({STATE.name}); run `submit --go` first")
    return json.loads(STATE.read_text(encoding="utf-8"))


def _job_lines(api, job_id: str, tail: int) -> list[str]:
    lines = [line.rstrip("\n") for line in api.fetch_job_logs(job_id=job_id)]
    marked = [line for line in lines if any(marker in line for marker in MARKERS)]
    return (marked or lines)[-tail:]


def _stage(job) -> str:
    stage = getattr(getattr(job, "status", None), "stage", None)
    return str(getattr(stage, "value", stage) or "")


def refuse_duplicates(api) -> None:
    """One opt-meta job at a time: a second would spend the reservation twice and hold two GPUs."""
    for other in api.list_jobs():
        if _stage(other) in ACTIVE_STAGES and (getattr(other, "labels", None) or {}).get("lane") == "opt-meta":
            raise SystemExit(f"REFUSED: an opt-meta job is already running: {getattr(other, 'id', '?')}")


def reconcile(api, job) -> dict | None:
    """Release the ledger reservation once the job is over, priced by its recorded running time. A job
    that is still running, or whose reservation is already released, returns without a release."""
    if _stage(job) not in TERMINAL_STAGES:
        return None
    seconds = getattr(getattr(job, "durations", None), "running_secs", None)
    if seconds is None:
        return None
    return budget_guard.release(PROVIDER, RESERVATION, actual_wall_s=seconds, status=_stage(job).lower())


def cmd_submit(args: argparse.Namespace) -> int:
    lane = check_lane()
    script = job_script()
    spec = build_spec(args.bucket)
    worst, headroom, after = budget_guard.preflight_check(PROVIDER, FLAVOR, TIMEOUT_SECONDS)
    with tempfile.TemporaryDirectory(prefix="opt_meta_bundle_") as td:
        bundle = Path(td) / "opt_meta.bundle"
        size = build_bundle(bundle)
        shown = dict(spec, command=["bash", "-lc", f"<{JOB_SCRIPT.name}: {len(script.splitlines())} lines>"])
        print(
            json.dumps(
                {
                    "lane": lane,
                    "job_script_syntax": bash_syntax(script),
                    "bundle_bytes": size,
                    "bucket": args.bucket,
                    "prefix": PREFIX,
                    "budget": {
                        "effective_usd_before": headroom["effective"],
                        "worst_case_usd": worst,
                        "effective_usd_after": after,
                    },
                    "job": shown,
                },
                indent=2,
                sort_keys=True,
            )
        )
        print("COST_ESTIMATE ~4.6 h on one h200 at ~$5/h = ~$23 (Modal: 3 h 49 m for 53 of 60 launches)")
        if not args.go:
            print("DRY-RUN: nothing uploaded, nothing submitted. Re-run with --go after [OP] authorization.")
            return 0
        api, token = _api()
        refuse_duplicates(api)
        print("bucket:", args.bucket, ensure_bucket(api, args.bucket))
        print("bundle:", json.dumps(sync_verified(api, args.bucket, bundle.parent, f"{PREFIX}/inputs", up=True)))
        submitted = api.run_job(
            image=spec["image"],
            command=spec["command"],
            flavor=spec["flavor"],
            timeout=spec["timeout"],
            name=spec["name"],
            labels=spec["labels"],
            env=spec["env"],
            secrets={"HF_TOKEN": token},
        )
        job_id = str(getattr(submitted, "id", submitted))
    try:
        reserved = budget_guard.reserve(
            PROVIDER,
            RESERVATION,
            job_id=job_id,
            seat=SEAT,
            track=TRACK,
            flavor=FLAVOR,
            timeout_s=TIMEOUT_SECONDS,
            notes=f"official compare + cold measure {HEAD_COMMIT[:12]}, one h200",
        )
    except budget_guard.BudgetExceededError as exc:
        api.cancel_job(job_id=job_id)
        raise SystemExit(f"job {job_id} was cancelled and nothing is reserved: {exc}") from exc
    STATE.write_text(
        json.dumps(
            {
                "job_id": job_id,
                "bucket": args.bucket,
                "prefix": PREFIX,
                "head": HEAD_COMMIT,
                "base": BASE_COMMIT,
                "timeout_seconds": TIMEOUT_SECONDS,
                "reservation": RESERVATION,
                "worst_case_usd": reserved["entry"]["worst_case_usd"],
                "effective_usd_after": reserved["headroom_after"]["effective"],
                "submitted": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            indent=2,
        ),
        encoding="utf-8",
        newline="\n",
    )
    print("SUBMITTED:", job_id, "| bucket:", args.bucket, "| prefix:", PREFIX)
    print(
        "RESERVED:",
        json.dumps(
            {
                "worst_case_usd": reserved["entry"]["worst_case_usd"],
                "effective_usd_after": reserved["headroom_after"]["effective"],
            }
        ),
    )
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    api, _ = _api()
    state = _state()
    job = api.inspect_job(job_id=state["job_id"])
    status = getattr(job, "status", None)
    fields = {"id": state["job_id"], "status": _stage(job)}
    if getattr(status, "message", None):
        fields["message"] = str(status.message)
    for key in ("name", "url", "created_at", "started_at", "finished_at"):
        if getattr(job, key, None) is not None:
            fields[key] = str(getattr(job, key))
    if getattr(job, "durations", None) is not None:
        fields["running_secs"] = getattr(job.durations, "running_secs", None)
    print(json.dumps(fields, indent=2, sort_keys=True))
    done = reconcile(api, job)
    if done and done.get("released"):
        print("RECONCILED:", json.dumps(done))
    for line in _job_lines(api, state["job_id"], args.tail):
        print(line[:200])
    return 0


def cmd_logs(args: argparse.Namespace) -> int:
    api, _ = _api()
    state = _state()
    for line in _job_lines(api, state["job_id"], args.tail):
        print(line[:400])
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    api, _ = _api()
    state = _state()
    into = Path(args.into) / state["prefix"]
    for name, prefix in (("results", f"{state['prefix']}/results/{ROW_ID}"), ("logs", f"{state['prefix']}/logs")):
        report = sync_verified(api, state["bucket"], into / name, prefix, up=False, strict=False)
        print(("PULLED " if not report["mismatch"] else "PULLED_WITH_MISMATCH ") + json.dumps(report))
    print("into:", into)
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    api, _ = _api()
    state = _state()
    api.cancel_job(job_id=state["job_id"])
    print("CANCELLED", state["job_id"])
    for _ in range(12):
        time.sleep(5)
        done = reconcile(api, api.inspect_job(job_id=state["job_id"]))
        if done and done.get("released"):
            print("RECONCILED:", json.dumps(done))
            return 0
    print("the reservation is released once the job reports a terminal stage: run `status` to reconcile")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="opt-meta official benchmark on one HF Jobs h200.")
    sub = parser.add_subparsers(dest="command", required=True)
    submit = sub.add_parser("submit", help="lane checks, bundle and spec; uploads and submits only with --go")
    submit.add_argument("--go", action="store_true", help="create the bucket if missing, upload the bundle, submit")
    submit.add_argument("--bucket", default=DEFAULT_BUCKET)
    submit.set_defaults(run=cmd_submit)
    for name, run, help_text in (
        ("status", cmd_status, "the lane's job and its last log lines"),
        ("logs", cmd_logs, "the job's marked log lines"),
        ("cancel", cmd_cancel, "stop the lane's job"),
    ):
        step = sub.add_parser(name, help=help_text)
        step.set_defaults(run=run)
        if name != "cancel":
            step.add_argument("--tail", type=int, default=40)
    pull = sub.add_parser("pull", help="download results and logs from the bucket")
    pull.add_argument("--into", default=str(HERE / "results"))
    pull.set_defaults(run=cmd_pull)
    args = parser.parse_args(argv)
    run: Callable[[argparse.Namespace], int] = args.run
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
