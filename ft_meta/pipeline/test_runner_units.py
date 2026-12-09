"""Unit tests for run_hfjobs_ft_meta.py's cloud budget gate and its watch/release path (standalone, no pytest).

    py ft_meta/pipeline/test_runner_units.py
Exit 0 = all pass, 1 = any failure. No network, and no write to the real ledger: every test that touches a
ledger runs the TEAM'S REAL budget_guard.py against a SYNTHETIC BUDGET_LEDGER.json in a temp dir, and every
Hub call (_submit / _inspect / _cancel / _job_logs) is replaced. Covers [OP]'s Dec 7 item 1 —
preflight_check -> reserve("hf_jobs", "ft-meta-bon-set2", ...) -> release on a terminal stage.

Deterministic output (no timestamps). The real ledger is only READ, once, for an informational line.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import shutil
import sys
import tempfile
import time
import types
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("run_hfjobs_ft_meta", HERE.parent / "run_hfjobs_ft_meta.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)

REAL_GUARD = runner.DEFAULT_BUDGET_GUARD
REAL_LEDGER = REAL_GUARD.parent / "BUDGET_LEDGER.json"
BUCKET = "RoosterCogburn77/halo-ft-meta"
JOB = "6bffffffffffffffffffff"
URL = f"https://huggingface.co/jobs/RoosterCogburn77/{JOB}"
RID = "ft-meta-bon-set2"
ORIGINALS = {name: getattr(runner, name) for name in ("_submit", "_inspect", "_cancel", "_job_logs", "_load_budget_guard", "time")}
FAILURES: list[str] = []


def report(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def synthetic_ledger(path: Path, free: float = 97.9, completed: float = 0.0) -> Path:
    """The team ledger's schema with one synthetic snapshot; h200 at the team's $5/h."""
    done = (
        [
            {
                "reservation_id": "synthetic-earlier",
                "job_id": "earlier",
                "seat": "S",
                "track": "t",
                "flavor": "h200",
                "actual_wall_s": 1.0,
                "est_usd": completed,
                "status": "completed",
                "finished_at_utc": "2026-12-07T00:00:00Z",
                "notes": "synthetic",
            }
        ]
        if completed
        else []
    )
    ledger = {
        "schema_version": 1,
        "policy": {"allow_personal_spend": False, "safety_buffer_usd": 5.0, "reconcile_warn_threshold_usd": 25.0},
        "providers": {
            "hf_jobs": {
                "free_credit_cap_usd": 150.0,
                "last_verified_snapshot": {"timestamp_utc": "2026-12-07T04:01:18Z", "source": "synthetic test ledger", "free_remaining_usd": free, "notes": "synthetic"},
                "rates_usd_per_hour": {"h200": 5.0, "h200x2": 10.0, "rtx-pro-6000": 3.5, "cpu-basic": 0.01},
                "in_flight_reservations": [],
                "completed_since_snapshot": done,
            }
        },
    }
    path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def run_main(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = runner.main(argv)
    return rc, out.getvalue(), err.getvalue()


def fake_info(stage: str, running_secs, message: str | None = None):
    return types.SimpleNamespace(
        id=JOB,
        status=types.SimpleNamespace(stage=stage, message=message),
        durations=types.SimpleNamespace(running_secs=running_secs, scheduling_secs=4, total_secs=(running_secs or 0) + 4),
    )


class Hub:
    """Stands in for every Hub call the runner makes; records what it was asked."""

    def __init__(self, readings=(), logs=("log line 1", "log line 2")) -> None:
        self.readings = list(readings)
        self.logs = list(logs)
        self.submitted: list[tuple[dict, str]] = []
        self.cancelled: list[tuple[str, str | None]] = []
        self.inspected = 0

    def install(self) -> "Hub":
        runner._submit = self._submit
        runner._inspect = self._inspect
        runner._cancel = self._cancel
        runner._job_logs = self._job_logs
        return self

    def _submit(self, job: dict, name: str):
        self.submitted.append((job, name))
        return types.SimpleNamespace(id=JOB, url=URL)

    def _inspect(self, job_id: str, namespace: str | None):
        self.inspected += 1
        if self.inspected > 1000:  # a reading sequence that cannot converge must stop the test, never spin
            raise SystemExit(f"test Hub: polling did not converge ({self.inspected} readings)")
        reading = self.readings.pop(0) if len(self.readings) > 1 else self.readings[0]
        if isinstance(reading, Exception):
            raise reading
        return reading

    def _cancel(self, job_id: str, namespace: str | None) -> None:
        self.cancelled.append((job_id, namespace))

    def _job_logs(self, job_id: str, namespace: str | None) -> list[str]:
        return list(self.logs)


def in_flight(ledger: Path) -> list[dict]:
    return json.loads(ledger.read_text(encoding="utf-8"))["providers"]["hf_jobs"]["in_flight_reservations"]


def completed(ledger: Path) -> list[dict]:
    return json.loads(ledger.read_text(encoding="utf-8"))["providers"]["hf_jobs"]["completed_since_snapshot"]


def test_pure_helpers() -> None:
    table = {"150m": 9000, "15m": 900, "2h": 7200, "6h": 21600, "90s": 90, "480": 480, "1d": 86400}
    bad = [k for k, v in table.items() if runner._timeout_secs(k) != v]
    report("timeout_table", not bad, f"(bad={bad})")
    refused = False
    try:
        runner._timeout_secs("1.5h")  # never submit a timeout this parser cannot price
    except ValueError:
        refused = True
    report("timeout_the_parser_cannot_price_is_refused", refused)
    bad = []
    units = {"s": 1, "m": 60, "h": 3600, "d": 3600 * 24}
    for name, spec in runner.STAGES.items():
        text = spec["timeout"]
        hub_secs = int(float(text[:-1]) * units[text[-1]]) if text[-1] in units else int(text)  # the Hub's own parse
        try:
            if runner._timeout_secs(text) != hub_secs:
                bad.append((name, text))
        except ValueError:
            bad.append((name, text))
    report("every_stage_timeout_parses_like_the_hub", not bad, f"(stages={len(runner.STAGES)} bad={bad})")
    report("bon_timeout_is_150m", runner.STAGES["bon"]["timeout"] == "150m" and runner._timeout_secs("150m") == 9000)
    got = [runner._reservation_id(s, n) for s, n in (("bon", 2), ("bon", 1), ("bon", None), ("stage3", None), ("stage3", 2))]
    want = ["ft-meta-bon-set2", "ft-meta-bon-set1", "ft-meta-bon", "ft-meta-stage3", "ft-meta-stage3"]
    report("reservation_id", got == want, f"(got={got})")
    report("namespace_read_from_the_job_url", runner._namespace_of(URL) == "RoosterCogburn77" and runner._namespace_of(None) is None)
    hub_agrees: object
    try:
        from huggingface_hub._jobs_api import TERMINAL_JOB_STAGES  # noqa: PLC0415 — the comparison is the point

        hub_agrees = tuple(s.value for s in TERMINAL_JOB_STAGES) == runner.TERMINAL_STAGES
        detail = f"(hub={tuple(s.value for s in TERMINAL_JOB_STAGES)})"
    except Exception as exc:  # noqa: BLE001
        hub_agrees, detail = "not compared: the hub is not importable here", f"({type(exc).__name__})"
    report("terminal_stages_match_the_hub", hub_agrees is True, detail + f" runner={runner.TERMINAL_STAGES}")


def test_gate(tmp: Path) -> None:
    guard = runner._load_budget_guard(REAL_GUARD)
    ok = guard is not None and all(callable(getattr(guard, n, None)) for n in ("preflight_check", "reserve", "release", "load_ledger", "compute_headroom"))
    report("the_team_guard_loads_by_path", ok, f"({REAL_GUARD})")
    if guard is None:
        return
    os.environ["HF_TOKEN"] = "unit-test-placeholder-never-sent"  # _submit is replaced; the runner only checks it is set
    runner.time = types.SimpleNamespace(monotonic=time.monotonic, strftime=time.strftime, sleep=lambda _s: None)
    hub = Hub().install()
    ledger = synthetic_ledger(tmp / "l1.json")
    go = ["--go", "--bucket", BUCKET, "--ledger", str(ledger)]

    rc, _out, err = run_main(["bon", *go])
    report("bon_go_requires_an_explicit_set", rc == 3 and not hub.submitted and "--bon-set" in err, f"(rc={rc})")
    rc, _out, _err = run_main(["stage3", "--bon-set", "2", "--bucket", BUCKET, "--ledger", str(ledger)])
    report("bon_set_refused_on_other_stages", rc == 3, f"(rc={rc})")
    code = None
    try:
        run_main(["bon", "--bon-set", "3"])
    except SystemExit as exc:
        code = exc.code
    report("bon_set_3_is_not_a_choice", code == 2, f"(argparse exit={code})")
    rc, _out, _err = run_main(["bon", "--job", "x", "--bucket", BUCKET])
    report("watch_flags_refused_on_a_stage", rc == 3, f"(rc={rc})")
    rc, _out, _err = run_main(["watch"])
    report("watch_needs_job_and_reservation", rc == 2, f"(rc={rc})")
    rc, _out, _err = run_main(["watch", "--job", JOB, "--reservation", RID, "--budget-guard", str(tmp / "nope.py")])
    report("watch_without_the_guard_refuses", rc == 4, f"(rc={rc})")

    rc, out, _err = run_main(["bon", "--bon-set", "2", "--bucket", BUCKET, "--ledger", str(ledger)])
    spec = json.loads(out[: out.index("\nnotes:")])
    report(
        "dry_run_passes_the_set_to_the_job",
        rc == 0 and spec["job"]["env"].get("BON_SET") == "2" and spec["job"]["timeout"] == "150m" and not hub.submitted,
        f"(rc={rc} env={spec['job']['env']} timeout={spec['job']['timeout']})",
    )
    report(
        "dry_run_shows_the_gate",
        '"worst_case_usd": 12.5' in out and f'"reservation": "{RID}"' in out and '"headroom_after": 80.4' in out,
        f"({[line for line in out.splitlines() if line.startswith('BUDGET_PREFLIGHT')][:1]})",
    )
    rc, out, _err = run_main(["bon", "--bucket", BUCKET, "--ledger", str(ledger)])
    spec = json.loads(out[: out.index("\nnotes:")])
    report("dry_run_without_a_set_touches_nothing", rc == 0 and "BON_SET" not in spec["job"]["env"] and "ft-meta-bon\"" in out, f"(env={spec['job']['env']})")

    short = synthetic_ledger(tmp / "l2.json", free=17.0)  # 17 - 0 - 0 - 5 = 12.00 effective: cannot hold a $12.50 worst case
    rc, _out, err = run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(short)])
    report("preflight_refuses_a_short_ledger_before_submitting", rc == 4 and not hub.submitted and "BUDGET PREFLIGHT REFUSED" in err, f"(rc={rc})")
    rc, _out, err = run_main(["bon", "--bon-set", "2", "--bucket", BUCKET, "--ledger", str(short)])
    report("dry_run_reports_the_same_refusal", rc == 4 and "BUDGET PREFLIGHT REFUSED" in err, f"(rc={rc})")
    rc, out, _err = run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--budget-guard", str(tmp / "nope.py")])
    report("no_guard_no_go", rc == 4 and not hub.submitted and "BUDGET: UNKNOWN" in out, f"(rc={rc})")
    unknown = runner.STAGES["bon"]["flavor"]
    rc, _out, err = run_main(["bon", "--bon-set", "2", "--bucket", BUCKET, "--flavor", "no-such-flavor", "--ledger", str(ledger)])
    report("an_unpriced_flavor_is_refused", rc == 4 and "unknown flavor" in err, f"(rc={rc} flavor={unknown})")


def test_launch_and_release(tmp: Path) -> None:
    guard = runner._load_budget_guard(REAL_GUARD)
    if guard is None:
        return
    runner.time = types.SimpleNamespace(monotonic=time.monotonic, strftime=time.strftime, sleep=lambda _s: None)
    ledger = synthetic_ledger(tmp / "l3.json")
    hub = Hub().install()
    rc, out, err = run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(ledger)])
    held = in_flight(ledger)
    entry = held[0] if held else {}
    report(
        "go_submits_then_reserves",
        rc == 0
        and len(held) == 1
        and entry.get("reservation_id") == RID
        and entry.get("job_id") == JOB
        and entry.get("worst_case_usd") == 12.5
        and entry.get("timeout_s") == 9000
        and entry.get("seat") == "GLM"
        and entry.get("track") == "ft-meta"
        and entry.get("flavor") == "h200"
        and f"RESERVED '{RID}'" in out
        and f"watch --job {JOB} --reservation {RID} --namespace RoosterCogburn77" in out,
        f"(rc={rc} entry={entry})",
    )
    report("the_job_is_named_after_the_set", bool(hub.submitted) and hub.submitted[-1][1] == "ft-meta-bon-set2", f"(name={hub.submitted[-1][1] if hub.submitted else None})")
    report("the_job_gets_the_set_in_its_env", bool(hub.submitted) and hub.submitted[-1][0]["env"].get("BON_SET") == "2" and hub.submitted[-1][0]["timeout"] == "150m")
    hr = guard.compute_headroom(json.loads(ledger.read_text(encoding="utf-8")), "hf_jobs")
    report("the_reservation_holds_the_worst_case", hr["reserved"] == 12.5 and hr["effective"] == 80.4, f"(headroom={hr})")
    before = ledger.read_bytes()
    rc, out, _err = run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(ledger)])
    report(
        "relaunch_over_a_live_reservation_is_refused",
        rc == 4 and len(hub.submitted) == 1 and "RESERVATION CONFLICT" in out and ledger.read_bytes() == before,
        f"(rc={rc} submits={len(hub.submitted)})",
    )

    hub = Hub(
        readings=[
            fake_info("SCHEDULING", None),
            fake_info("RUNNING", 100),
            OSError("getaddrinfo failed"),
            fake_info("RUNNING", 2000),
            fake_info("COMPLETED", 3904),
        ]
    ).install()
    log = tmp / "logs" / "bon2.log"
    rc, out, err = run_main(["watch", "--job", JOB, "--reservation", RID, "--namespace", "RoosterCogburn77", "--ledger", str(ledger), "--log", str(log), "--poll-secs", "0"])
    done = completed(ledger)
    report(
        "watch_releases_on_a_terminal_stage",
        rc == 0
        and in_flight(ledger) == []
        and len(done) == 1
        and done[0]["reservation_id"] == RID
        and done[0]["job_id"] == JOB
        and done[0]["actual_wall_s"] == 3904.0
        and done[0]["status"] == "completed"
        and "failed_polls=1" in out
        and "RELEASED 'ft-meta-bon-set2'" in out,
        f"(rc={rc} done={done})",
    )
    report(
        "released_figure_is_the_hub_running_secs",
        bool(done) and done[0]["est_usd"] == round(3904 / 3600 * 5.0, 2) == 5.42,
        f"(est_usd={done[0]['est_usd'] if done else None}; [OP] reconciled Set 1 at 3,904 s = $5.42)",
    )
    blob = log.read_bytes()
    report("watch_writes_the_final_log_in_lf", blob == b"log line 1\nlog line 2\n", f"(bytes={blob!r})")
    hr = guard.compute_headroom(json.loads(ledger.read_text(encoding="utf-8")), "hf_jobs")
    report("the_release_restores_the_headroom", hr["reserved"] == 0.0 and hr["completed"] == 5.42 and hr["effective"] == 87.48, f"(headroom={hr})")

    twice = synthetic_ledger(tmp / "l10.json")
    hub = Hub().install()
    run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(twice)])
    hub = Hub(readings=[fake_info("COMPLETED", 3904), OSError("blip"), fake_info("COMPLETED", 3904)]).install()
    rc, out, _err = run_main(["watch", "--job", JOB, "--reservation", RID, "--ledger", str(twice), "--poll-secs", "0"])
    report(
        "terminal_needs_two_consecutive_readings",
        hub.inspected == 4 and rc == 0 and in_flight(twice) == [] and "failed_polls=1" in out,
        f"(readings={hub.inspected} rc={rc} in_flight={len(in_flight(twice))})",
    )

    empty = synthetic_ledger(tmp / "l6.json")
    before = empty.read_bytes()
    hub = Hub(readings=[fake_info("COMPLETED", 3904)]).install()
    rc, out, _err = run_main(["watch", "--job", JOB, "--reservation", RID, "--ledger", str(empty), "--poll-secs", "0"])
    report("a_completed_job_with_nothing_to_release_is_flagged", rc == 5 and "nothing to release" in out and empty.read_bytes() == before, f"(rc={rc})")

    other = synthetic_ledger(tmp / "l4.json")
    hub = Hub().install()
    run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(other)])
    hub = Hub(readings=[fake_info("RUNNING", 50), fake_info("ERROR", 321, message="exit code 1")]).install()
    rc, out, _err = run_main(["watch", "--job", JOB, "--reservation", RID, "--ledger", str(other), "--poll-secs", "0"])
    done = completed(other)
    report(
        "a_failed_job_is_released_as_error",
        rc == 1 and in_flight(other) == [] and len(done) == 1 and done[0]["status"] == "error" and done[0]["actual_wall_s"] == 321.0 and done[0]["est_usd"] == 0.45 and "exit code 1" in out,
        f"(rc={rc} done={done})",
    )

    stuck = synthetic_ledger(tmp / "l5.json")
    hub = Hub().install()
    run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(stuck)])
    before = stuck.read_bytes()
    hub = Hub(readings=[fake_info("RUNNING", 10)]).install()
    rc, _out, err = run_main(["watch", "--job", JOB, "--reservation", RID, "--ledger", str(stuck), "--poll-secs", "0", "--max-hours", "0"])
    report("a_watch_that_sees_no_terminal_stage_leaves_the_reservation", rc == 6 and stuck.read_bytes() == before and "LEFT IN PLACE" in err, f"(rc={rc})")

    none_secs = synthetic_ledger(tmp / "l8.json")
    hub = Hub().install()
    run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(none_secs)])
    before = none_secs.read_bytes()
    hub = Hub(readings=[fake_info("DELETED", None)]).install()
    rc, _out, err = run_main(["watch", "--job", JOB, "--reservation", RID, "--ledger", str(none_secs), "--poll-secs", "0"])
    report("no_running_secs_is_never_released_by_guess", rc == 5 and none_secs.read_bytes() == before and "NOT releasing automatically" in err, f"(rc={rc})")


def test_reserve_failures(tmp: Path) -> None:
    real = runner._load_budget_guard(REAL_GUARD)
    if real is None:
        return
    runner.time = types.SimpleNamespace(monotonic=time.monotonic, strftime=time.strftime, sleep=lambda _s: None)

    class AlwaysFailing:
        def __init__(self, inner) -> None:
            self.inner = inner

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def reserve(self, *_a, **_k):
            raise self.inner.BudgetExceededError("simulated: the ledger cannot be written")

    ledger = synthetic_ledger(tmp / "l7.json")
    hub = Hub().install()
    runner._load_budget_guard = lambda _path: AlwaysFailing(real)
    try:
        rc, _out, err = run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(ledger)])
    finally:
        runner._load_budget_guard = ORIGINALS["_load_budget_guard"]
    report(
        "a_reserve_failure_cancels_the_submitted_job",
        rc == 5 and hub.cancelled == [(JOB, "RoosterCogburn77")] and "RESERVATION FAILED" in err and "cancelled job" in err,
        f"(rc={rc} cancelled={hub.cancelled})",
    )

    class BlipsOnce:
        def __init__(self, inner) -> None:
            self.inner, self.calls = inner, 0

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def reserve(self, *a, **k):
            self.calls += 1
            if self.calls == 1:  # a write that blips BEFORE saving (the guard removes its temp file)
                raise OSError("simulated: the ledger is locked for an instant")
            return self.inner.reserve(*a, **k)

    ledger = synthetic_ledger(tmp / "l9.json")
    hub = Hub().install()
    flaky = BlipsOnce(real)
    runner._load_budget_guard = lambda _path: flaky
    try:
        rc, out, _err = run_main(["bon", "--bon-set", "2", "--go", "--bucket", BUCKET, "--ledger", str(ledger)])
    finally:
        runner._load_budget_guard = ORIGINALS["_load_budget_guard"]
    held = in_flight(ledger)
    report(
        "a_reserve_that_blips_once_is_retried_not_lost",
        rc == 0 and flaky.calls == 2 and not hub.cancelled and len(held) == 1 and held[0]["job_id"] == JOB and "RESERVED" in out,
        f"(rc={rc} reserve_calls={flaky.calls} cancelled={hub.cancelled})",
    )


def real_ledger_line() -> None:
    """Informational only: the real ledger is other seats' live state, so it is read and printed, never asserted."""
    guard = runner._load_budget_guard(REAL_GUARD)
    if guard is None or not REAL_LEDGER.is_file():
        print("info real ledger: not on this machine — not read")
        return
    try:
        worst_case, headroom, after = guard.preflight_check("hf_jobs", "h200", 9000, ledger_path=REAL_LEDGER)
        print("info real ledger (read-only, this instant): " + json.dumps({"worst_case_usd": worst_case, "headroom": headroom, "after": after}, sort_keys=True))
    except guard.BudgetExceededError as exc:
        print(f"info real ledger: bon set 2 would be REFUSED right now — {exc}")


def main() -> int:
    preferred = Path(os.environ.get("TEMP", ".")) / "opencode"
    tmp = Path(tempfile.mkdtemp(prefix="ft_meta_runner_units_", dir=preferred if preferred.is_dir() else None))
    had_token = "HF_TOKEN" in os.environ
    try:
        test_pure_helpers()
        test_gate(tmp)
        test_launch_and_release(tmp)
        test_reserve_failures(tmp)
    finally:
        for name, value in ORIGINALS.items():
            setattr(runner, name, value)
        if not had_token:
            os.environ.pop("HF_TOKEN", None)
        shutil.rmtree(tmp, ignore_errors=True)
    real_ledger_line()
    print(f"SUMMARY failures={len(FAILURES)}" + (f" {FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
