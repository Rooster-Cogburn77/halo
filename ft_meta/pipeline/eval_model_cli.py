"""ft-meta lane: one-command model scorer (the L1 `eval_model_cli.py` shape, v3).

PHASE1_DESIGN.md v2.1 §7. Scores a served model against an eval dataset dir
(`items.jsonl` + `MANIFEST.json` + `dbs/`) by:

  1. rendering each item's contract-pinned prompt (frozen at generation time),
  2. POSTing it to an OpenAI-compatible endpoint (`--base-url`, e.g. a vLLM
     server started per reproduce.sh / jobs/*.sh with the pinned chat template
     and the `muse_glimmer` reasoning/tool parsers),
  3. verifying the answer content with the locked verifier (`sql_verifier`),
  4. reporting per-suite execution-equivalence pass rates + item-bootstrap 95%
     CIs, and optionally paired-delta CIs against a baseline verdicts file.

v3 changes ([OP] pre-probe audit, Dec 5):

- **Truncation trap (fix #1):** `--max-tokens` default 2048 -> 4096. The pinned
  template's reasoning strength defaults to HIGH, and on B2/B3/Spider SQL a
  2,048 cap truncates inside `to=self` -> `finish_reason="length"` with
  `content=None` -> a `no-content` 0.0 that poisons the base-gap reading with
  truncation instead of SQL skill. 4096 matches F6's `max_completion_length`.
  `length_truncated_count` (+ per-suite) is now recorded in results.json.
- **Per-band visibility (fix #2):** verdict rows carry `band` + `db_id`;
  results.json gains `per_band_mean` so the B1/B2/B3 band decision is immediate.
- **Resilience (fix #3):** `chat_completion` gets 2 retries with 2s backoff;
  a final transport failure records an `http-error:<Exc>` fail-verdict row
  instead of aborting the whole arm (one transient drop must not zero 510
  calls' output).
- **Hygiene (fix #4):** results.json records the SELECTED items file's pin
  (`files[items_filename]`) in `data_sha256`, not always `dataset_sha256`.
- **Watchpoint 1 (`[OP]`, Dec 5):** results.json + stdout also report
  `http_error_count` / `http_error_by_suite`, so the band check can gate on
  zero transport-blip rows — they are recorded as `http-error:` fails and
  never silently counted as model skill.

v2 changes ([OP] audit, Dec 5):

- **Fixed the guaranteed TypeError** in the per-suite mean (the comprehension
  iterated int seed keys) and the **zero-item suite filter** (suite is now read
  per item first — `generate_data.py` v2 stamps it — then the manifest, then the
  band fallback; an empty scored set exits non-zero instead of silently
  scoring nothing).
- **Throughput:** `ThreadPoolExecutor(max_workers=16)` over (item, seed) pairs;
  verdicts are sorted by (item_id, seed) before writing, so output order is
  deterministic regardless of completion order.
- **Trace logging:** every verdict row carries the raw `content`, the
  `reasoning_content` (when the server separates it), `finish_reason`, and
  token `usage`.
- **`--top-k`** (default 20, sampled arms; greedy sends top_k -1 / top_p 1.0
  per the L1 settings), **`--data-sha256` enforced** against
  `MANIFEST.json`'s `dataset_sha256`, and **paired item bootstrap 95% CIs**
  (single-arm CI, plus delta CI when `--baseline-verdicts` is given).

Local-dir mode is complete. URL mode fetches `MANIFEST.json`, `items.jsonl`
and every `dbs/*.sqlite` over HTTP and verifies each file against the
manifest's sha256 map before scoring; live-HF-resolve verification against a
real Hub dataset is a Phase-2-polish item (see README.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from reasoning_stats import paired_vs_base as reasoning_paired_vs_base
from reasoning_stats import summarize as summarize_reasoning
from sql_verifier import Verdict, reward, verify_item

BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 42


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # nosec B310 - https URLs only by contract
        return response.read()


def load_dataset(source: str, items_filename: str = "items.jsonl") -> tuple[list[dict], dict]:
    """Return (items, manifest) from a local dir or a base URL, sha256-verified.

    `items_filename` selects the items file inside the dataset (the probe
    subset ships `items_probe.jsonl` alongside the full `items.jsonl`).
    [OP] audit fix #3: BOTH modes verify the items file against
    manifest["files"], and DB bytes are fetched/read ONCE per distinct
    db_file (the Spider ood_real suite reuses 20 DBs across 983 items —
    per-item reads were a 50x waste in URL mode)."""
    if source.startswith("http://") or source.startswith("https://"):
        manifest = json.loads(_fetch(source.rstrip("/") + "/MANIFEST.json"))
        items_raw = _fetch(source.rstrip("/") + "/" + items_filename)
        if manifest["files"].get(items_filename) != _sha256_bytes(items_raw):
            raise SystemExit(f"{items_filename} sha256 does not match MANIFEST.json")
        items = [json.loads(line) for line in items_raw.decode("utf-8").splitlines() if line.strip()]
        db_cache: dict[str, bytes] = {}
        for item in items:
            if item["db_file"] not in db_cache:
                db_raw = _fetch(source.rstrip("/") + "/" + item["db_file"])
                if manifest["files"].get(item["db_file"]) != _sha256_bytes(db_raw):
                    raise SystemExit(f"{item['db_file']} sha256 does not match MANIFEST.json")
                db_cache[item["db_file"]] = db_raw
            item["_db_bytes"] = db_cache[item["db_file"]]
        return items, manifest
    root = Path(source)
    manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    items_raw = (root / items_filename).read_bytes()
    if manifest["files"].get(items_filename) != _sha256_bytes(items_raw):
        raise SystemExit(f"{items_filename} sha256 does not match MANIFEST.json")
    items = [json.loads(line) for line in items_raw.decode("utf-8").splitlines() if line.strip()]
    db_cache: dict[str, bytes] = {}
    for item in items:
        if item["db_file"] not in db_cache:
            db_bytes = (root / item["db_file"]).read_bytes()
            if manifest["files"].get(item["db_file"]) != _sha256_bytes(db_bytes):
                raise SystemExit(f"{item['db_file']} sha256 does not match MANIFEST.json")
            db_cache[item["db_file"]] = db_bytes
        item["_db_bytes"] = db_cache[item["db_file"]]
    return items, manifest


def chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    temperature: float,
    seed: int,
    top_p: float,
    top_k: int,
    max_tokens: int,
    logprobs: bool = False,
    timeout: int = 600,
) -> dict:
    """One OpenAI-compatible chat completion; returns content + trace fields.

    ``logprobs=True`` (the Stage-2 sampler only) also asks for each generated token's logprob and
    returns ``mean_nll``, the sample's mean negative log-likelihood — the "mean CE loss on the
    samples" the kit sizes an offline-GRPO ``min_log_prob`` start from. Absent fields read as None.
    ``timeout`` is the client's per-request limit in seconds (the sampler raises it: with many
    concurrent streams a slow one is normal, and a client timeout would restart the sample from zero)."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if logprobs:
        payload["logprobs"] = True
    if temperature > 0:
        payload["top_p"] = top_p
        payload["top_k"] = top_k
    else:
        # L1 greedy settings: temperature 0, top_p 1.0, top_k -1.
        payload["top_p"] = 1.0
        payload["top_k"] = -1
    request = urllib.request.Request(  # nosec B310
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
        body = json.loads(response.read().decode("utf-8"))
    choice = body["choices"][0]
    message = choice["message"]
    # [AGY-2] cross-seat catch (verified against a vLLM 0.32.0 live serve +
    # halo/inference/response.py:53-59): vLLM emits parsed CoT under
    # message["reasoning"]; SGLang uses "reasoning_content". Read both —
    # probe #2's verdicts dropped 510/510 reasoning traces on the single-key
    # read (scoring reads `content`, so the band readings were unaffected).
    reasoning = message.get("reasoning")
    if reasoning is None:
        reasoning = message.get("reasoning_content")
    mean_nll = None
    if logprobs:
        # vLLM's chat shape: choice["logprobs"]["content"] = [{"token", "logprob", ...}, ...]; read defensively.
        entries = (choice.get("logprobs") or {}).get("content") or []
        nlls = [-float(e["logprob"]) for e in entries if isinstance(e, dict) and isinstance(e.get("logprob"), (int, float))]
        if nlls:
            mean_nll = round(sum(nlls) / len(nlls), 6)
    return {
        "content": message.get("content"),
        "reasoning_content": reasoning,
        "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage"),
        "mean_nll": mean_nll,
    }


def _score_task(
    base_url: str,
    arm: str,
    args: argparse.Namespace,
    item: dict,
    seed: int,
) -> tuple[dict, int, dict, Any]:
    """One (item, seed) unit: complete, then verify against the locked verifier.

    [OP] fix #3: the request gets 2 retries with 2s backoff; a final transport
    failure records an `http-error:<Exc>` fail-verdict row instead of aborting
    the whole arm."""
    completion: dict | None = None
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            completion = chat_completion(
                base_url,
                arm,
                item["prompt"],
                temperature=args.temperature,
                seed=seed,
                top_p=args.top_p,
                top_k=args.top_k,
                max_tokens=args.max_tokens,
            )
            last_exc = None
            break
        except Exception as exc:
            # Any transport/parse failure is retried, then recorded — never fatal.
            last_exc = exc
            if attempt < 2:
                time.sleep(2)
    if completion is None:
        assert last_exc is not None
        error_row = {
            "content": None,
            "reasoning_content": None,
            "finish_reason": "http-error",
            "usage": None,
            "error": f"{type(last_exc).__name__}: {last_exc}",
        }
        return item, seed, error_row, Verdict(False, f"http-error:{type(last_exc).__name__}")
    verdict = verify_item(
        item["_db_bytes"],
        completion["content"],
        item["gold_rows"],
        ordered=item["ordered"],
        gold_sql=item["gold_sql"],
        column_permutation=item.get("_ood_perm", False),
    )
    return item, seed, completion, verdict


def bootstrap_ci(per_item: dict[str, float]) -> tuple[float, float]:
    """Item-level bootstrap 95% CI of the suite mean (deterministic: fixed seed)."""
    items = sorted(per_item)
    if not items:
        return (0.0, 0.0)
    rng = random.Random(BOOTSTRAP_SEED)
    values = [per_item[i] for i in items]
    n = len(values)
    means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[max(0, int(0.025 * BOOTSTRAP_RESAMPLES))]
    hi = means[min(BOOTSTRAP_RESAMPLES - 1, int(0.975 * BOOTSTRAP_RESAMPLES))]
    return (round(lo, 6), round(hi, 6))


def is_ood_real_row(item: dict, manifest_suite: str) -> bool:
    """Whether a row belongs to the ood_real corpus — the §17 amendment's scope.

    By identity, not by the label the suite filter scores under: the Spider probe ships its rows
    labelled ``suite: "probe"`` inside a MANIFEST whose ``suite`` is ``"ood_real"``, so a test on the
    scoring label alone can never fire there. (Peer review, Dec 6: 450 Spider calls in the paired eval
    would have been scored strict while the wrapper claimed the amendment was on.)"""
    labels = (item.get("suite"), item.get("band"), manifest_suite)
    return any(isinstance(v, str) and v.strip().lower() == "ood_real" for v in labels)


def mark_ood_permutation(scored: list[dict], manifest_suite: str) -> int:
    """Flag the ood_real rows for the single-column-permutation rule; returns how many were flagged."""
    marked = 0
    for item in scored:
        if is_ood_real_row(item, manifest_suite):
            item["_ood_perm"] = True
            marked += 1
    return marked


def paired_item_deltas(results, baseline_scores, suite_of) -> dict[str, dict[str, float]]:
    """Per suite, each item's MEAN delta over its seeds against the baseline.

    The item is the sampling unit and its seeds are repeated measures of it. Bootstrapping the raw
    (item, seed) rows treats one item's seeds as independent and narrows the interval by up to about
    sqrt(seeds) (peer review, Dec 6); this is the same unit the single-arm CI already uses."""
    by: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for item, seed, _completion, verdict in results:
        key = (item["item_id"], seed)
        if key in baseline_scores:
            by[suite_of(item)][item["item_id"]].append(reward(verdict) - baseline_scores[key])
    return {
        suite: {iid: sum(v) / len(v) for iid, v in sorted(items.items())}
        for suite, items in sorted(by.items())
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible vLLM endpoint")
    ap.add_argument("--arm", required=True, help="served model name (vLLM --served-model-name / --lora-modules name)")
    ap.add_argument("--data-url", required=True, help="eval dataset dir or base URL")
    ap.add_argument("--data-sha256", default=None, help="enforced against MANIFEST.json dataset_sha256")
    ap.add_argument("--items-filename", default="items.jsonl", help="items file inside the dataset (probe subsets ship items_probe.jsonl)")
    ap.add_argument("--suites", default="dev,fresh,ood_real,canary")
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=4096, help="generation cap — [OP] fix #1: the pinned template's reasoning strength defaults to HIGH; a 2048 cap truncates inside to=self on SQL answers (finish_reason=length, content=None)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N items (smoke)")
    ap.add_argument("--baseline-verdicts", default=None, help="baseline verdicts.jsonl for paired delta CIs")
    ap.add_argument(
        "--ood-column-permutation",
        action="store_true",
        help="ood_real rows ONLY ([OP] decision 3, design §17 pre-registration): accept a single "
        "consistent column permutation across all rows (Spider table-level column-order "
        "insensitivity); parametric bands stay strictly positional",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    # [OP] (Dec 6): the reasoning-collapse watch — mean to=self reasoning TOKEN length, stub rows,
    # pass rate by reasoning-length tercile and sample traces land in results.json beside the pass rate.
    ap.add_argument("--reasoning-tokenizer-model", default=None, help="tokenizer source for EXACT to=self token counts (omit: chars + chars/4 estimate only)")
    ap.add_argument("--reasoning-tokenizer-revision", default=None)
    ap.add_argument("--reasoning-samples", type=int, default=3, help="sample traces kept per arm (shortest + median)")
    args = ap.parse_args(argv)

    items, manifest = load_dataset(args.data_url, args.items_filename)
    if args.data_sha256:
        # [OP] audit fix #3: accept the manifest-level dataset_sha256, the
        # per-file sha of the SELECTED items file, or probe_sha256 — the old
        # single-pin check broke items_probe.jsonl runs.
        accepted = {
            manifest.get("dataset_sha256"),
            manifest.get("files", {}).get(args.items_filename),
            manifest.get("probe_sha256"),
        } - {None}
        if args.data_sha256 not in accepted:
            raise SystemExit(
                f"--data-sha256 {args.data_sha256} matches none of the manifest pins "
                f"{sorted(accepted)}"
            )
    manifest_suite = manifest.get("suite", "")
    suites = {s.strip() for s in args.suites.split(",") if s.strip()}
    seeds = [int(s) for s in args.seeds.split(",")]

    def suite_of(item: dict) -> str:
        return item.get("suite") or manifest_suite or str(item.get("band", "dev")).lower()

    scored = [i for i in items if suite_of(i) in suites]
    if args.limit:
        scored = scored[: args.limit]
    if not scored:
        print(
            f"NO ITEMS SCORED: suites={sorted(suites)} manifest_suite={manifest_suite!r} "
            f"item_suites={sorted({suite_of(i) for i in items})}",
            file=sys.stderr,
        )
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # §17 ood_real amendment: the single-permutation rule applies to ood_real rows only; parametric
    # bands keep the locked positional semantics. The rows are found by corpus IDENTITY (their own
    # suite/band label or their dataset's), and a request that matches nothing is refused: a silent
    # no-op here would score Spider strict under an "amended" label.
    ood_rows = 0
    if args.ood_column_permutation:
        ood_rows = mark_ood_permutation(scored, manifest_suite)
        if ood_rows == 0:
            raise SystemExit(
                f"--ood-column-permutation was requested but none of the {len(scored)} selected rows belongs to "
                f"the ood_real corpus (suites={sorted(suites)} manifest_suite={manifest_suite!r}); refusing to run "
                f"as a silent no-op"
            )
        print(f"ood_column_permutation: applied to {ood_rows}/{len(scored)} selected rows", file=sys.stderr)
    tasks = [(item, seed) for item in scored for seed in seeds]
    results: list[tuple[dict, int, dict, Any]] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(_score_task, args.base_url, args.arm, args, item, seed)
            for item, seed in tasks
        ]
        for future in futures:
            results.append(future.result())

    # Deterministic order regardless of completion order.
    results.sort(key=lambda r: (r[0]["item_id"], r[1]))

    verdicts_path = args.out_dir / "verdicts.jsonl"
    stats: dict[tuple[str, int], list[float]] = defaultdict(list)
    per_item: dict[str, dict[str, float]] = defaultdict(dict)
    band_scores: dict[str, list[float]] = defaultdict(list)
    subfamily_scores: dict[str, list[float]] = defaultdict(list)
    length_count = 0
    length_by_suite: dict[str, int] = defaultdict(int)
    http_error_count = 0
    http_error_by_suite: dict[str, int] = defaultdict(int)
    verdict_rows: list[dict] = []
    with verdicts_path.open("w", encoding="utf-8", newline="\n") as vh:
        for item, seed, completion, verdict in results:
            suite = suite_of(item)
            score = reward(verdict)
            stats[(suite, seed)].append(score)
            per_item[suite].setdefault(item["item_id"], []).append(score)
            # [OP] fix #2: per-band visibility + truncation accounting.
            if item.get("band"):
                band_scores[str(item["band"])].append(score)
            if item.get("subfamily"):
                subfamily_scores[str(item["subfamily"])].append(score)
            if completion.get("finish_reason") == "length":
                length_count += 1
                length_by_suite[suite] += 1
            # [OP] readback watchpoint 1: transport blips counted separately so
            # the band check never mistakes them for model failures.
            if verdict.reason.startswith("http-error:"):
                http_error_count += 1
                http_error_by_suite[suite] += 1
            row = {
                "item_id": item["item_id"],
                "suite": suite,
                "seed": seed,
                "band": item.get("band"),
                "db_id": item.get("db_id"),
                "passed": verdict.passed,
                "reason": verdict.reason,
                "content": completion["content"],
                "reasoning_content": completion["reasoning_content"],
                "finish_reason": completion["finish_reason"],
                "usage": completion["usage"],
            }
            if completion.get("error"):
                row["error"] = completion["error"]
            verdict_rows.append(row)
            vh.write(json.dumps(row, sort_keys=True) + "\n")

    per_suite_seed = {
        f"{suite}|seed{seed}": round(sum(v) / len(v), 6) for (suite, seed), v in sorted(stats.items()) if v
    }
    per_suite_mean = {
        suite: round(
            sum(sum(vals) for vals in vs.values()) / sum(len(vals) for vals in vs.values()), 6
        )
        for suite in sorted({s for s, _ in stats})
        if (vs := {seed: v for (s, seed), v in stats.items() if s == suite})
    }
    per_suite_ci = {
        suite: list(
            bootstrap_ci({iid: sum(v) / len(v) for iid, v in per_item[suite].items()})
        )
        for suite in sorted(per_suite_mean)
    }
    delta_ci = None
    delta_mean = None
    delta_n = None
    baseline_rows: list[dict] = []
    if args.baseline_verdicts:
        baseline = {}
        for line in Path(args.baseline_verdicts).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                baseline_rows.append(row)
                baseline[(row["item_id"], row["seed"])] = 1.0 if row["passed"] else 0.0
        # Item is the unit: each item's mean delta over its seeds, then the item-level bootstrap.
        item_deltas = paired_item_deltas(results, baseline, suite_of)
        delta_ci = {suite: list(bootstrap_ci(d)) for suite, d in item_deltas.items() if d}
        delta_mean = {
            suite: round(sum(d.values()) / len(d), 6) for suite, d in item_deltas.items() if d
        }
        delta_n = {suite: len(d) for suite, d in item_deltas.items() if d}

    per_band_mean = {
        band: round(sum(v) / len(v), 6) for band, v in sorted(band_scores.items()) if v
    }
    per_subfamily_mean = {
        sf: round(sum(v) / len(v), 6) for sf, v in sorted(subfamily_scores.items()) if v
    }
    # [OP] (Dec 6, Stage-1 mid-run): the reasoning-collapse watch. An SFT arm can hold its pass rate
    # while its to=self turn shrinks to a canned stub; execution accuracy alone would not show it.
    reasoning_tokenizer = None
    if args.reasoning_tokenizer_model:
        try:
            from transformers import AutoTokenizer

            reasoning_tokenizer = AutoTokenizer.from_pretrained(
                args.reasoning_tokenizer_model, revision=args.reasoning_tokenizer_revision
            )
        except Exception as exc:  # exact tokens refine the readback; chars are always reported
            print(f"reasoning tokenizer unavailable ({type(exc).__name__}: {exc}); reporting chars only", file=sys.stderr)
    reasoning_stats = summarize_reasoning(
        verdict_rows, reasoning_tokenizer, samples=args.reasoning_samples, label=args.arm
    )
    reasoning_paired = (
        reasoning_paired_vs_base(verdict_rows, baseline_rows, reasoning_tokenizer) if baseline_rows else None
    )
    results_out = {
        "arm": args.arm,
        "base_url": args.base_url,
        "data_url": args.data_url,
        "items_filename": args.items_filename,
        # [OP] fix #4: record the SELECTED items file's pin, not always the
        # manifest-level dataset_sha256.
        "data_sha256": manifest.get("files", {}).get(args.items_filename),
        "manifest_dataset_sha256": manifest.get("dataset_sha256"),
        "temperature": args.temperature,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "seeds": seeds,
        "n_scored": len(scored),
        "per_suite_seed_pass_rate": per_suite_seed,
        "per_suite_mean": per_suite_mean,
        "per_band_mean": per_band_mean,
        "per_subfamily_mean": per_subfamily_mean,
        "length_truncated_count": length_count,
        "length_truncated_by_suite": dict(length_by_suite),
        "http_error_count": http_error_count,
        "http_error_by_suite": dict(http_error_by_suite),
        "per_suite_item_bootstrap_ci95": per_suite_ci,
        # Unit = item (each item's mean delta over its seeds), matching the single-arm CI's unit.
        "paired_delta_ci95_vs_baseline": delta_ci,
        "paired_delta_mean_vs_baseline": delta_mean,
        "paired_delta_n_items": delta_n,
        # [OP] (Dec 6): to=self reasoning length, stub rows, pass rate by reasoning-length tercile and
        # sample traces — the reasoning-collapse watch, beside the pass rate it must be read with.
        "reasoning_stats": reasoning_stats,
        "reasoning_paired_vs_baseline": reasoning_paired,
        # §17 pre-registration record: was the ood_real single-permutation
        # amendment active for this run, and did any ood_real rows exist?
        "ood_column_permutation": {
            "requested": bool(args.ood_column_permutation),
            "applied": bool(args.ood_column_permutation) and any(i.get("_ood_perm") for i in scored),
            "rows_applied": ood_rows,
            "rule": "ood_real rows by corpus identity (item suite/band label or the dataset's manifest suite)",
        },
    }
    (args.out_dir / "results.json").write_text(
        json.dumps(results_out, sort_keys=True, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(per_suite_mean, sort_keys=True))
    print(json.dumps(per_band_mean, sort_keys=True))
    print(json.dumps(per_subfamily_mean, sort_keys=True))
    print(
        json.dumps(
            {
                "length_truncated_count": length_count,
                "length_by_suite": dict(length_by_suite),
                "http_error_count": http_error_count,
            },
            sort_keys=True,
        )
    )
    print(json.dumps(per_suite_ci, sort_keys=True))
    print(
        "REASONING_STATS:",
        json.dumps(
            {
                "reasoning_tokens_exact_mean": (reasoning_stats.get("reasoning_tokens_exact") or {}).get("mean"),
                "reasoning_tokens_exact_median": (reasoning_stats.get("reasoning_tokens_exact") or {}).get("median"),
                "reasoning_chars_mean": (reasoning_stats.get("reasoning_chars") or {}).get("mean"),
                "stub_share": reasoning_stats.get("stub_share"),
                "pass_rate_by_reasoning_tercile": reasoning_stats.get("pass_rate_by_reasoning_tercile"),
            },
            sort_keys=True,
        ),
    )
    if reasoning_paired:
        print("REASONING_PAIRED_VS_BASELINE:", json.dumps(reasoning_paired, sort_keys=True))
    print(f"verdicts={verdicts_path}")
    return 0


if __name__ == "__main__":
    if not hasattr(sqlite3.Connection, "deserialize"):
        raise SystemExit("python sqlite3.deserialize missing (needs 3.11+)")
    sys.exit(main())
