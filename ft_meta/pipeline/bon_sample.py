"""ft-meta lane: Stage-2 Base-Arm BoN sampler + locked-verifier scorer + mixed-group filter.

THE PIVOT ([OP], Dec 6, after the paired eval): the synthetic-plan SFT is dropped — it gave no BIRD
gain, regressed the parametric guard and collapsed `to=self` to a ~70-token canned plan. Stage-2 now
samples from the BASE model at an 8,192-token cap (base showed 0 truncations in 180 BIRD calls there,
median `to=self` ~1,750 tokens) and Stage-3 trains offline GRPO directly on the base.

IN-CONTAINER: runs against a live vLLM serve of the base model (`--arm base`). For every input item:

  - N completions at the locked BoN sampling settings (T=0.7, top_p 0.95, top_k 20; seed 42+i per
    sample — deterministic), each with up to 3 transport attempts — one blip never aborts the run;
  - each completion scored by the LOCKED verifier (`verify_item`: authorizer whitelist, 5e7 VM
    budget, 10k row cap, single-fence extraction contract) against database bytes that were
    sha256-verified BEFORE the first call;
  - a group is USABLE only if every sample finished cleanly (`finish_reason == "stop"`, non-empty
    answer) AND is MIXED (1 <= passes <= N-1). A truncated or failed sample is never turned into an
    empty negative: its whole group is dropped and counted.

THE ROW IS THE KIT'S (peer review, Dec 6): scripts/training/grpo/offline.py renders each completion
as template(prompt + completion_messages) minus template(prompt), so `prompt` and each completion are
MESSAGE LISTS; a completion is the assistant message with BOTH `reasoning_content` and `content`.

MONEY GUARDS for a run this size:
  --checkpoint PATH        every finished (item, seed) sample is appended as it completes; a rerun
                           with the same path skips them (bon.sh pushes it every 10 minutes)
  --wall-budget-secs N     no NEW sample starts once N seconds of sampling have elapsed; the groups
                           it leaves incomplete are dropped and counted (never written as negatives)

GRPO prompts come from TRAIN suites ONLY — BIRD-dev and Spider-dev are 100% eval-only
(zero-overlap lock, design §20.2/§21).

Determinism: items processed in sorted item_id order; seeds fixed; output rows sorted by item_id;
no wall-clock fields in the dataset (timing lives in the report only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError

from eval_model_cli import chat_completion
from sql_verifier import Verdict, reward, verify_item

N_DEFAULT = 8
MIXED_MIN = 1  # 1 <= passes <= N-1 (all-pass/all-fail excluded — [OP] audit fix 4)
MIXED_MAX = 7
ATTEMPTS = 3
BACKOFF_S = 2.0
REQUEST_TIMEOUT_S = 1800  # with many concurrent streams each one is slow; a client timeout would restart a sample from zero
PROGRESS_EVERY = 200
# Only these are retried. The first version retried ANY exception, and so recorded a programming error
# (a wrong keyword argument) as 48 `http-error` samples and returned rc 0 — a whole run spent for zero
# groups, silently. Caught by the local end-to-end test (test_bon_e2e_local.py) before any launch.
TRANSPORT_ERRORS = (URLError, HTTPException, TimeoutError, OSError, json.JSONDecodeError)


# --- pure, locally testable -------------------------------------------------------


def mixed_group(passes: int, n: int, lo: int = MIXED_MIN, hi: int = MIXED_MAX) -> bool:
    return lo <= passes <= hi and passes < n and passes > 0


def group_exclusion(passes: int, n: int, lo: int = MIXED_MIN, hi: int = MIXED_MAX) -> str | None:
    if passes == n:
        return "all-pass"
    if passes == 0:
        return "all-fail"
    if not (lo <= passes <= hi):
        return "out-of-mixed-range"
    return None


def sample_is_valid(sample: dict) -> bool:
    """A trajectory the policy actually completed: a normal stop with a non-empty answer."""
    return sample.get("finish_reason") == "stop" and isinstance(sample.get("content"), str) and bool(sample["content"].strip())


def invalid_reason(sample: dict) -> str | None:
    if sample_is_valid(sample):
        return None
    reason = sample.get("finish_reason")
    if reason == "length":
        return "truncated"
    if reason == "http-error" or sample.get("error"):
        return "http-error"
    if reason == "budget-exhausted":
        return "budget-exhausted"
    if sample.get("content") is None:
        return "no-content"
    if not str(sample.get("content", "")).strip():
        return "empty-content"
    return f"finish:{reason}"


def group_verdict(samples: list[dict], rewards: list[float]) -> str | None:
    """Why a group cannot be trained on, or None when it is complete and mixed."""
    bad = [r for r in (invalid_reason(s) for s in samples) if r]
    if bad:
        return f"invalid-sample:{bad[0]}"
    return group_exclusion(sum(1 for r in rewards if r > 0), len(samples))


def build_grpo_row(item: dict, samples: list[dict], rewards: list[float]) -> dict:
    """The kit's offline-GRPO row: message lists + rewards + scalar provenance."""
    return {
        "prompt": [{"role": "user", "content": item["prompt"]}],
        "completions": [
            [{"role": "assistant", "reasoning_content": s.get("reasoning_content") or "", "content": s["content"]}]
            for s in samples
        ],
        "rewards": rewards,
        "item_id": item["item_id"],
        "suite": item.get("suite"),
        "band": item.get("band"),
        "subfamily": item.get("subfamily"),
        "db_id": item.get("db_id"),
        "db_sha256": item.get("db_sha256"),
        "passes": sum(1 for r in rewards if r > 0),
        "n_samples": len(samples),
    }


def sample_meta(samples: list[dict]) -> list[dict]:
    """Per-sample provenance (sidecar file): why it ended and how long its to=self turn was."""
    out = []
    for s in samples:
        usage = s.get("usage") if isinstance(s.get("usage"), dict) else {}
        out.append(
            {
                "finish_reason": s.get("finish_reason"),
                "reasoning_chars": len(s.get("reasoning_content") or ""),
                "content_chars": len(s.get("content") or "") if s.get("content") else 0,
                "completion_tokens": usage.get("completion_tokens"),
                "mean_nll": s.get("mean_nll"),
                "error": s.get("error"),
            }
        )
    return out


def resolve_db(dbs_dir: Path, db_file: str) -> Path:
    """db_file may be 'dbs/x.sqlite' (synthetic items) or 'x.sqlite' (BIRD-train)."""
    direct = dbs_dir / db_file
    if direct.exists():
        return direct
    alt = dbs_dir / Path(db_file).name
    if alt.exists():
        return alt
    raise FileNotFoundError(f"db not found for {db_file} under {dbs_dir}")


def verify_databases(items: list[tuple[dict, Path]], digest_of=None) -> list[str]:
    """Every item's database must hash to the sha256 its gold was computed on. Empty list = all good.

    Runs BEFORE the first sample: the locked verifier is only meaningful on the exact bytes."""
    digest_of = digest_of or (lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest())
    problems = []
    seen: dict[tuple[str, str, str], str] = {}
    for item, dbs_dir in items:
        try:
            path = resolve_db(dbs_dir, item["db_file"])
        except FileNotFoundError as exc:
            problems.append(str(exc))
            continue
        key = (str(path), item["item_id"], item.get("db_sha256", ""))
        if key in seen:
            continue
        seen[key] = "x"
        actual = digest_of(path)
        if actual != item.get("db_sha256"):
            problems.append(f"{item['item_id']}: db {path.name} sha256 {actual[:16]} != item's {str(item.get('db_sha256'))[:16]}")
    return problems


def sample_with_retry(chat, request: dict, *, attempts: int = ATTEMPTS, backoff: float = BACKOFF_S, sleeper=time.sleep) -> dict:
    """Up to ``attempts`` tries for TRANSPORT failures; the last one is RECORDED, never raised.

    Anything else (a TypeError from a wrong argument, a KeyError from a bad response shape) is a bug,
    not a blip: it raises immediately, so a broken sampler fails loudly instead of returning rc 0 with
    every group lost."""
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return chat(**request)
        except TRANSPORT_ERRORS as exc:
            last = exc
            if attempt < attempts - 1:
                sleeper(backoff)
    assert last is not None
    return {
        "content": None,
        "reasoning_content": None,
        "finish_reason": "http-error",
        "usage": None,
        "mean_nll": None,
        "error": f"{type(last).__name__}: {last}",
    }


def budget_exhausted(budget_secs: float, elapsed_secs: float) -> bool:
    """True once the wall budget (0 = none) has elapsed: no NEW sample may start."""
    return budget_secs > 0 and elapsed_secs >= budget_secs


def load_checkpoint(path: Path) -> dict[tuple[str, int], dict]:
    """Finished samples from a previous run, keyed (item_id, seed); unreadable lines are skipped."""
    done: dict[tuple[str, int], dict] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            comp = rec["completion"]
            if comp.get("finish_reason") == "budget-exhausted":
                continue  # never finished: a resumed run retries it
            done[(rec["item_id"], int(rec["seed"]))] = comp
        except (KeyError, TypeError, ValueError):
            continue  # a half-written last line from a kill
    return done


def append_checkpoint(fh, item_id: str, seed: int, completion: dict) -> None:
    fh.write(json.dumps({"item_id": item_id, "seed": seed, "completion": completion}, sort_keys=True, ensure_ascii=False) + "\n")
    fh.flush()


# --- main ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--arm", default="base")
    ap.add_argument("--items", action="append", required=True, help="items.jsonl path (repeatable)")
    ap.add_argument("--items-dbs", action="append", required=True, help="paired dbs dir (repeatable, same order)")
    ap.add_argument("--n-samples", type=int, default=N_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="cap items per source (cost control; 0 = all)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--request-timeout", type=int, default=REQUEST_TIMEOUT_S)
    ap.add_argument("--logprobs", action="store_true", help="ask the server for per-token logprobs and record each sample's mean NLL; falls back silently if the server declines")
    ap.add_argument("--checkpoint", type=Path, default=None, help="rolling JSONL of finished samples; a rerun skips them")
    ap.add_argument("--wall-budget-secs", type=float, default=0, help="stop STARTING new samples after this many seconds (0 = none)")
    ap.add_argument("--out", type=Path, required=True, help="offline_grpo_mixed.jsonl destination")
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args(argv)

    if len(args.items) != len(args.items_dbs):
        print("--items and --items-dbs must pair 1:1", file=sys.stderr)
        return 2

    items: list[tuple[dict, Path]] = []
    for ip, dp in zip(args.items, args.items_dbs):
        rows = [json.loads(l) for l in Path(ip).open(encoding="utf-8") if l.strip()]
        rows.sort(key=lambda r: r["item_id"])
        if args.limit:
            rows = rows[: args.limit]
        items.extend((r, Path(dp)) for r in rows)
    print(f"items loaded: {len(items)}", flush=True)

    problems = verify_databases(items)
    if problems:
        print(f"DB VERIFICATION FAILED ({len(problems)}): {problems[:5]}", file=sys.stderr)
        return 3
    db_bytes = {item["item_id"]: resolve_db(dbs_dir, item["db_file"]).read_bytes() for item, dbs_dir in items}
    print(f"db verification OK ({len({i['db_id'] for i, _ in items})} databases)", flush=True)

    done = load_checkpoint(args.checkpoint) if args.checkpoint else {}
    tasks = [(item, i) for item, _db in items for i in range(args.n_samples) if (item["item_id"], i) not in done]
    print(f"samples already finished (checkpoint): {len(done)} | to sample: {len(tasks)}", flush=True)

    logprobs_state = {"on": bool(args.logprobs), "declined": 0}
    t0 = time.time()

    def sample_one(task: tuple[dict, int]) -> tuple[str, int, dict]:
        item, i = task
        if budget_exhausted(args.wall_budget_secs, time.time() - t0):
            return item["item_id"], i, {"content": None, "reasoning_content": None, "finish_reason": "budget-exhausted", "usage": None, "mean_nll": None}
        # chat_completion's parameter is `model` (the served model name / LoRA module name).
        request = dict(
            base_url=args.base_url,
            model=args.arm,
            prompt=item["prompt"],
            temperature=args.temperature,
            seed=42 + i,
            top_p=args.top_p,
            top_k=args.top_k,
            max_tokens=args.max_tokens,
            timeout=args.request_timeout,
        )
        if logprobs_state["on"]:
            try:
                return item["item_id"], i, chat_completion(**request, logprobs=True)
            except HTTPError as exc:
                if exc.code // 100 == 4 and exc.code != 429:
                    # The server declines the logprobs REQUEST itself (not a blip): stop asking for it.
                    logprobs_state["declined"] += 1
                    logprobs_state["on"] = False
                else:
                    return item["item_id"], i, sample_with_retry(chat_completion, {**request, "logprobs": True})
            except Exception:
                return item["item_id"], i, sample_with_retry(chat_completion, {**request, "logprobs": True})
        return item["item_id"], i, sample_with_retry(chat_completion, request)

    completions: dict[tuple[str, int], dict] = dict(done)
    finished = 0
    processed = 0
    ckpt_fh = None
    if args.checkpoint is not None:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        ckpt_fh = args.checkpoint.open("a", encoding="utf-8", newline="\n")
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(sample_one, t) for t in tasks]
            for fut in futures:
                item_id, i, comp = fut.result()
                completions[(item_id, i)] = comp
                processed += 1
                if comp.get("finish_reason") != "budget-exhausted":
                    finished += 1
                    if ckpt_fh is not None:
                        append_checkpoint(ckpt_fh, item_id, i, comp)
                if processed % PROGRESS_EVERY == 0:
                    print(f"progress: {processed}/{len(tasks)} sampled | {int(time.time() - t0)} s elapsed", flush=True)
    finally:
        if ckpt_fh is not None:
            ckpt_fh.close()

    out_rows: list[dict] = []
    prov_rows: list[dict] = []
    stats: Counter = Counter()
    per_source: Counter = Counter()
    invalid_by_reason: Counter = Counter()
    for item, dbs_dir in items:
        samples = [completions.get((item["item_id"], i), {"content": None, "finish_reason": "missing"}) for i in range(args.n_samples)]
        rewards: list[float] = []
        for s in samples:
            content = s.get("content")
            if not isinstance(content, str) or not content.strip():
                v = Verdict(False, "invalid-sample:none")
            else:
                v = verify_item(db_bytes[item["item_id"]], content, item["gold_rows"], ordered=item["ordered"], gold_sql=item["gold_sql"])
            rewards.append(reward(v))
            stats[f"reward:{v.reason.split(':')[0]}"] += 1
            bad = invalid_reason(s)
            if bad:
                invalid_by_reason[bad] += 1
        excl = group_verdict(samples, rewards)
        if excl:
            stats[f"excluded:{excl.split(':')[0]}"] += 1
            if excl.startswith("invalid-sample"):
                stats[f"excluded_detail:{excl}"] += 1
            continue
        out_rows.append(build_grpo_row(item, samples, rewards))
        prov_rows.append({"item_id": item["item_id"], "samples": sample_meta(samples), "rewards": rewards})
        per_source[item.get("db_id") or item.get("suite") or "?"] += 1

    order = sorted(range(len(out_rows)), key=lambda k: out_rows[k]["item_id"])
    out_rows = [out_rows[k] for k in order]
    prov_rows = [prov_rows[k] for k in order]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as fh:
        for row in out_rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    prov_path = args.out.with_name(args.out.stem + ".provenance.jsonl")
    with prov_path.open("w", encoding="utf-8", newline="\n") as fh:
        for row in prov_rows:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    kept_samples = [s for row in prov_rows for s in row["samples"]]
    reasoning_chars = sorted(s["reasoning_chars"] for s in kept_samples)
    comp_tokens = sorted(s["completion_tokens"] for s in kept_samples if isinstance(s.get("completion_tokens"), int))
    nlls = [s["mean_nll"] for s in kept_samples if isinstance(s.get("mean_nll"), (int, float))]
    pass_counts = Counter(row["passes"] for row in out_rows)
    report = {
        "arm": args.arm,
        "n_items": len(items),
        "n_mixed_groups": len(out_rows),
        "yield_pct": round(100.0 * len(out_rows) / max(1, len(items)), 2),
        "n_samples_per_item": args.n_samples,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "seed_base": 42,
            "max_tokens": args.max_tokens,
            "workers": args.workers,
        },
        "resumed_from_checkpoint": len(done),
        "sampling_wall_secs": round(time.time() - t0, 1),
        "wall_budget_secs": args.wall_budget_secs,
        "stats": dict(sorted(stats.items())),
        "invalid_samples_by_reason": dict(sorted(invalid_by_reason.items())),
        "per_db_mixed": dict(sorted(per_source.items())),
        "passes_histogram": {str(k): v for k, v in sorted(pass_counts.items())},
        "kept_samples_reasoning_chars": {
            "n": len(reasoning_chars),
            "median": reasoning_chars[len(reasoning_chars) // 2] if reasoning_chars else None,
            "p90": reasoning_chars[min(int(len(reasoning_chars) * 0.9), len(reasoning_chars) - 1)] if reasoning_chars else None,
            "max": reasoning_chars[-1] if reasoning_chars else None,
        },
        "kept_samples_completion_tokens": {
            "n": len(comp_tokens),
            "median": comp_tokens[len(comp_tokens) // 2] if comp_tokens else None,
            "p90": comp_tokens[min(int(len(comp_tokens) * 0.9), len(comp_tokens) - 1)] if comp_tokens else None,
            "max": comp_tokens[-1] if comp_tokens else None,
        },
        "kept_samples_mean_nll": {
            "n": len(nlls),
            "mean": round(sum(nlls) / len(nlls), 5) if nlls else None,
            "requested": bool(args.logprobs),
            "declined": logprobs_state["declined"],
        },
        "row_schema": "prompt: [user message]; completions: [[assistant message with reasoning_content + content]]; rewards: float",
    }
    args.report.write_text(json.dumps(report, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, sort_keys=True)[:2400])
    print(f"dataset: {args.out} ({len(out_rows)} groups) | provenance: {prov_path} | report: {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
