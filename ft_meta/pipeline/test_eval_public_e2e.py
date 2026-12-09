"""End-to-end test of jobs/eval_public.sh inside the Halo serve image ($0): the REAL wrapper, the REAL data helper and the
REAL evaluator (eval_model_cli.py + sql_verifier.py), against a stand-in world: a local origin for the dataset repo and the
two archives with tiny databases, and a stand-in `vllm serve`, placed first on PATH, that answers an item's gold SQL to the
adapter and a wrong query to the base.

What it proves: the wrapper exits 0 with its COMPLETE marker; every arm is scored on all three suites (base 0.0, grpo_ep2
1.0, paired +1.0, sampled over three seeds and greedy); the serve line carries exactly the measured flags; every output sits
under --out-dir and NOTHING is written inside the checkout; an output directory outside /tmp, a `..` in it and an unknown
--mode are refused before anything starts; --mode base and --mode adapter select their arms; --adapter-repo and
--dataset-repo reach the serve line and the helper; data that fails its check stops the run before the server starts.
No network beyond 127.0.0.1 and the Hub's public tokenizer files.

    docker run --rm -v <checkout>/ft_meta:/ft_meta:ro -w /tmp --entrypoint python3 \\
        public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 -B /ft_meta/pipeline/test_eval_public_e2e.py
Exit 0 = all pass (or SKIPPED on a system without /tmp), 1 = any failure.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_prepare_public_eval_data as world_mod  # noqa: E402  (the stand-in world)

FAILURES: list[str] = []
LANE = Path("/ft_meta")
WRAPPER = LANE / "jobs/eval_public.sh"
MODEL = "meta-models/Muse-Glimmer-30B"
REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
MEASURED_FLAGS = ["--revision", REVISION, "--enable-lora", "--max-lora-rank", "64", "--reasoning-parser", "muse_glimmer", "--tool-call-parser", "muse_glimmer", "--served-model-name", "base", "--max-model-len", "16384"]
SUITES = {"bird": (2, "bird"), "ood": (1, "probe"), "b4v3": (1, "probe")}


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"test {name} {'PASS' if ok else 'FAIL'} {detail}".rstrip())
    if not ok:
        FAILURES.append(name)


def snapshot(root: Path) -> dict:
    """Every file (size and mtime) and every folder of the checkout: compared before and after a run."""
    files = {str(p.relative_to(root)): ("file", p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(root.rglob("*")) if p.is_file()}
    return files | {str(d.relative_to(root)): ("dir",) for d in sorted(root.rglob("*")) if d.is_dir()}


# --- the stand-in vllm serve (a script first on PATH: it records its arguments, then serves an OpenAI-compatible API) ------

FAKE_SERVER = r'''
import json, sys, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
data_dir, models_log = sys.argv[1], sys.argv[2]
gold = {}
for rel in ("bird_probe/items.jsonl", "probe_oodreal/items_probe.jsonl", "probe_b4_v3/items.jsonl"):
    for line in open(f"{data_dir}/{rel}", encoding="utf-8"):
        if line.strip():
            item = json.loads(line)
            gold[item["prompt"]] = item["gold_sql"]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        self._send(200, {"data": [{"id": "base"}, {"id": "grpo_ep2"}]}) if self.path == "/v1/models" else self._send(200, {})
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        model = request.get("model")
        with open(models_log, "a") as fh:
            fh.write(model + "\n")
        if model not in ("base", "grpo_ep2"):
            self._send(404, {"error": {"message": "no such model", "type": "NotFoundError", "code": 404}}); return
        sql = gold.get(request["messages"][0]["content"], "SELECT 1;") if model == "grpo_ep2" else "SELECT 1;"
        self._send(200, {"id": "chatcmpl-stand-in", "object": "chat.completion", "model": model, "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "```sql\n" + sql + "\n```", "reasoning": "to=self: a stand-in answer"}}], "usage": {"prompt_tokens": 10, "completion_tokens": 12, "total_tokens": 22}})
ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever()
'''

FAKE_VLLM = """#!/usr/bin/env bash
# A stand-in for `vllm serve` (this test only): records its arguments and the cache environment it was handed, then serves
# an OpenAI-compatible API on port 8000.
printf '%s\\n' "$@" > "${FT_META_FAKE_VLLM_ARGS:?}"
printf 'HF_HOME=%s\\nVLLM_CACHE_ROOT=%s\\nTRITON_CACHE_DIR=%s\\nTORCHINDUCTOR_CACHE_DIR=%s\\nHF_TOKEN=%s\\n' "${HF_HOME-}" "${VLLM_CACHE_ROOT-}" "${TRITON_CACHE_DIR-}" "${TORCHINDUCTOR_CACHE_DIR-}" "${HF_TOKEN-}" > "${FT_META_FAKE_VLLM_ENV:?}"
exec python3 -B "${FT_META_FAKE_SERVER:?}" "${FT_META_FAKE_DATA_DIR:?}" "${FT_META_FAKE_MODELS_LOG:?}"
"""


def run_wrapper(args: list[str], env_extra: dict) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith("FT_META_") and k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.update(env_extra)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(["bash", str(WRAPPER), *args], env=env, capture_output=True, text=True, timeout=900)


def arms_of(summary: dict, prefix: str) -> dict:
    return {k: v for k, v in summary.items() if k.startswith(prefix + "_")}


def test_run(root: Path, bin_dir: Path, fake_server: Path, label: str, args: list[str], env_extra: dict, out_dir: Path) -> subprocess.CompletedProcess:
    args_file, models_log, env_file = root / f"{label}_vllm_args.txt", root / f"{label}_models.log", root / f"{label}_vllm_env.txt"
    for stale in (args_file, models_log, env_file):
        stale.unlink(missing_ok=True)
    env_extra = {**env_extra, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FT_META_FAKE_VLLM_ARGS": str(args_file), "FT_META_FAKE_VLLM_ENV": str(env_file), "FT_META_FAKE_SERVER": str(fake_server), "FT_META_FAKE_DATA_DIR": str(out_dir / "data"), "FT_META_FAKE_MODELS_LOG": str(models_log), "HOME": str(root / "home"), "FT_META_EVAL_WORKERS": "4"}
    before = snapshot(LANE)
    proc = run_wrapper(args, env_extra)
    after = snapshot(LANE)
    check(f"{label}_nothing_written_inside_the_checkout", before == after, str(sorted(set(after) ^ set(before)))[:200])
    new = sorted(set(after) - set(before))
    check(f"{label}_no_bytecode_folder_is_created_inside_the_checkout", not any(p.endswith("__pycache__") or "/__pycache__/" in p for p in new), str(new)[:200])
    if proc.returncode == 0:
        check(f"{label}_complete_marker_and_rc_0", "=== PUBLIC_EVAL_COMPLETE OUT=" in proc.stdout and "PUBLIC_EVAL_RC=0" in proc.stdout, proc.stderr[-300:])
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        for suite, (n_items, suite_key) in SUITES.items():
            arms = arms_of(summary, suite)
            check(f"{label}_{suite}_four_arms_scored", sorted(arms) == sorted(f"{suite}_{a}_{m}" for a in ("base", "ep2") for m in ("sampled", "greedy")), str(sorted(arms)))
            check(f"{label}_{suite}_base_fails_and_the_adapter_passes_on_every_item", all(arms[f"{suite}_base_{m}"]["pass"] == {suite_key: 0.0} and arms[f"{suite}_ep2_{m}"]["pass"] == {suite_key: 1.0} for m in ("sampled", "greedy")))
            check(f"{label}_{suite}_the_adapter_is_paired_against_base", all(arms[f"{suite}_ep2_{m}"]["delta_vs_base_mean"] == {suite_key: 1.0} and arms[f"{suite}_ep2_{m}"]["delta_vs_base_ci95"] == {suite_key: [1.0, 1.0]} and arms[f"{suite}_base_{m}"]["delta_vs_base_mean"] is None for m in ("sampled", "greedy")), str(arms[f"{suite}_ep2_sampled"]["delta_vs_base_ci95"]))
            check(f"{label}_{suite}_three_sampled_seeds_and_one_greedy_at_the_cap", arms[f"{suite}_base_sampled"]["seeds"] == [42, 137, 2026] and arms[f"{suite}_base_sampled"]["temperature"] == 0.7 and arms[f"{suite}_base_greedy"]["seeds"] == [42] and arms[f"{suite}_base_greedy"]["temperature"] == 0 and all(a["max_tokens"] == 8192 and a["n"] == n_items and a["truncated"] == 0 and a["http_errors"] == 0 for m in ("sampled", "greedy") for a in (arms[f"{suite}_base_{m}"], arms[f"{suite}_ep2_{m}"])), str({k: (v["n"], v["seeds"]) for k, v in arms.items()}))
            rows = {m: sum(1 for line in (out_dir / f"{suite}_ep2_{m}" / "verdicts.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()) for m in ("sampled", "greedy")}
            check(f"{label}_{suite}_three_verdict_rows_per_item_sampled_and_one_greedy", rows == {"sampled": 3 * n_items, "greedy": n_items}, str(rows))
        check(f"{label}_verdict_files_sit_under_the_output_directory", all((out_dir / f"{suite}_{a}_{m}" / "verdicts.jsonl").is_file() and (out_dir / f"{suite}_{a}_{m}" / "results.json").is_file() for suite in SUITES for a in ("base", "ep2") for m in ("sampled", "greedy")) and (out_dir / "vllm.log").is_file() and (out_dir / "data/PREP_SUMMARY.json").is_file())
        check(f"{label}_both_arms_were_asked_of_the_server", sorted(set(models_log.read_text().split())) == ["base", "grpo_ep2"])
        served_env = dict(line.split("=", 1) for line in env_file.read_text().splitlines() if "=" in line)
        check(f"{label}_the_server_gets_its_caches_under_the_output_directory_and_no_token", served_env.get("HF_HOME") == str(out_dir / "hf_home") and served_env.get("VLLM_CACHE_ROOT") == str(out_dir / "vllm_cache") and served_env.get("TRITON_CACHE_DIR") == str(out_dir / "triton_cache") and served_env.get("TORCHINDUCTOR_CACHE_DIR") == str(out_dir / "inductor_cache") and served_env.get("HF_TOKEN") == "", str(served_env))
        check(f"{label}_nothing_lands_in_the_home_folder", not list((root / "home").glob("**/*")) if (root / "home").is_dir() else True, str([str(p) for p in (root / "home").glob("**/*")][:5]))
    return proc


def main() -> int:
    if os.name != "posix" or not Path("/tmp").is_dir():
        print("SKIPPED: needs a POSIX /tmp; run this file inside the serve image")
        return 0
    if not (LANE / "muse-glimmer-reasoning-effort.jinja").is_file():
        print("FAIL before any run: the pinned template is missing from the lane folder")
        return 1
    root = Path(tempfile.mkdtemp(prefix="ft_meta_eval_public_e2e_", dir="/tmp"))
    world = world_mod.World(root / "world")
    bin_dir = root / "bin"
    bin_dir.mkdir()
    fake_server = root / "fake_vllm_server.py"
    fake_server.write_text(FAKE_SERVER, encoding="utf-8", newline="\n")
    (bin_dir / "vllm").write_text(FAKE_VLLM, encoding="utf-8", newline="\n")
    (bin_dir / "vllm").chmod((bin_dir / "vllm").stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    pins_file = root / "pins.json"
    pins_file.write_text(json.dumps(world.pins()), encoding="utf-8")
    base_env = {"FT_META_EVAL_SOURCES_FILE": str(pins_file), "FT_META_EVAL_HUB_BASE_URL": ""}
    try:
        # 1. the documented run: the literal output directory of the eval command, every other argument at its default
        shutil.rmtree("/tmp/ft_meta_eval", ignore_errors=True)
        out = Path("/tmp/ft_meta_eval")
        proc = test_run(root, bin_dir, fake_server, "default", ["--out-dir", "/tmp/ft_meta_eval"], base_env, out)
        check("default_rc_0", proc.returncode == 0, (proc.stderr or proc.stdout)[-400:])
        if proc.returncode == 0:
            got = (root / "default_vllm_args.txt").read_text().splitlines()
            check("default_the_serve_line_is_the_measured_one", got[:1] == ["serve"] and got[1] == MODEL and [a for a in got[2:] if a not in ("--lora-modules", f"grpo_ep2=RoosterCogburn77/ft-meta-adapter", "--chat-template", str(LANE / "muse-glimmer-reasoning-effort.jinja"))] == MEASURED_FLAGS, str(got))
            check("default_the_adapter_is_a_hub_repo_id_on_the_serve_line", "grpo_ep2=RoosterCogburn77/ft-meta-adapter" in got and "--chat-template" in got and str(LANE / "muse-glimmer-reasoning-effort.jinja") in got)
            check("default_the_summary_is_printed_for_both_arms", "consolidated summary" in proc.stdout and proc.stdout.count('"arm_dir"') == 12)
            check("default_the_evaluators_tokenizer_cache_sits_under_the_output_directory", (out / "hf_home").is_dir() and not (root / "home/.cache").exists())
            check("default_no_token_was_sent_by_the_data_step", world.auth_headers_seen == 0)
        # 2. the arguments reach where they go, and the modes select the arms
        out = root / "out_base_mode"
        proc = test_run(root, bin_dir, fake_server, "base_mode", ["--out-dir", str(out), "--mode", "base", "--suites", "bird,ood", "--adapter-repo", "someone/adapter-x", "--dataset-repo", "someone/dataset-y"], base_env, out)
        if proc.returncode == 0:
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            check("base_mode_scores_the_base_alone_unpaired", sorted(summary) == sorted(f"{s}_base_{m}" for s in ("bird", "ood") for m in ("sampled", "greedy")) and all(v["delta_vs_base_mean"] is None for v in summary.values()))
            check("base_mode_passes_the_adapter_repo_to_the_serve_line", "grpo_ep2=someone/adapter-x" in (root / "base_mode_vllm_args.txt").read_text().splitlines())
            check("base_mode_passes_the_dataset_repo_to_the_helper", json.loads((out / "data/PREP_SUMMARY.json").read_text(encoding="utf-8"))["dataset_repo"] == "someone/dataset-y")
        out = root / "out_adapter_mode"
        proc = test_run(root, bin_dir, fake_server, "adapter_mode", ["--out-dir", str(out), "--mode", "adapter", "--suites", "b4v3"], base_env, out)
        if proc.returncode == 0:
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            check("adapter_mode_scores_the_adapter_alone_unpaired", sorted(summary) == ["b4v3_ep2_greedy", "b4v3_ep2_sampled"] and all(v["delta_vs_base_mean"] is None for v in summary.values()))
        # 3. refusals before anything starts
        args_file = root / "refused_vllm_args.txt"
        args_file.unlink(missing_ok=True)
        for label, args, needle in (("outside_tmp", ["--out-dir", "./eval_out"], "must sit inside /tmp"), ("dotdot", ["--out-dir", "/tmp/a/../b"], "'..'"), ("bad_mode", ["--out-dir", str(root / "x"), "--mode", "sometimes"], "both, base or adapter"), ("unknown_argument", ["--nonsense"], "unknown argument")):
            proc = run_wrapper(args, {**base_env, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FT_META_FAKE_VLLM_ARGS": str(args_file)})
            check(f"refuses_{label}_with_rc_2_and_no_server", proc.returncode == 2 and needle in proc.stderr and not args_file.exists(), proc.stderr[-200:])
        check("a_refused_output_directory_is_not_created", not (root / "a").exists())
        # 4. data that fails its check stops the run before the server starts
        world.overrides["bird_probe/items.jsonl"] = world.bird_items + b"\n"
        args_file.unlink(missing_ok=True)
        proc = run_wrapper(["--out-dir", str(root / "out_bad_data"), "--suites", "bird"], {**base_env, "PATH": f"{bin_dir}:{os.environ['PATH']}", "FT_META_FAKE_VLLM_ARGS": str(args_file)})
        check("bad_data_stops_before_the_server_starts", proc.returncode == 3 and "could not be staged and verified" in proc.stderr and not args_file.exists(), proc.stderr[-300:])
        del world.overrides["bird_probe/items.jsonl"]
        # 5. a server that dies at once: the wrapper reports it and exits non-zero
        (bin_dir / "vllm").write_text("#!/usr/bin/env bash\necho 'a server that cannot start' >&2\nexit 1\n", encoding="utf-8", newline="\n")
        proc = run_wrapper(["--out-dir", str(root / "out_dead_server"), "--suites", "bird"], {**base_env, "PATH": f"{bin_dir}:{os.environ['PATH']}"})
        check("a_server_that_dies_is_reported_with_a_non_zero_exit", proc.returncode == 1 and "a server that cannot start" in proc.stdout + proc.stderr, proc.stderr[-200:])
    finally:
        world.close()
        shutil.rmtree(root / "home", ignore_errors=True)
    print(f"SUMMARY failures={len(FAILURES)}" + (f" tests={FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
