#!/usr/bin/env python3
"""Paired eval CLI for ``calendar_exact_v1`` (Track 14, ft-gemma): base vs LoRA adapter, one command.

    python3 ft_gemma/eval_calendar_v1.py --base-url http://127.0.0.1:8000/v1 --out-dir /tmp/ft_gemma_judge \
        --base-model base --adapter-model adapter [options]

Scores the served **base** model and the served **LoRA adapter** on the ``calendar_exact_v1`` splits
(``eval_seen``, ``eval_ood``, ``eval_canary``), across three seeds (42, 137, 2026) plus greedy, and pairs the
adapter against the base. Every request is ``POST {base_url}/chat/completions`` with exactly the body and key
order the lane's ``pipeline/sample_and_score.py`` uses, so the same item and seed get the same request under
both arms; the arm label never enters the request. Each reply is scored with the lane's exact
``pipeline/calendar_exact.verify(completion, item)``, where the completion is the thought channel wrapped
around the visible answer.

Statistics, all hand-rolled on the standard library (no scipy, no statsmodels), identical to the lane's:

* ``delta_ci95`` — an item-level bootstrap: each item's mean pass difference over its (mode, seed) configs is
  resampled with replacement 1,000 times under ``random.Random(42)``, and the 2.5/97.5 percentiles are
  interpolated linearly between the ordered draw values.
* ``mcnemar_exact_p`` — the two-sided exact binomial test of gained against lost; 1.0 when no pair differs.

Pinning: the split files are checked against the sha256 the generated ``MANIFEST.json`` records for each split
(a mismatch is a refusal, nothing is written), and the results carry ``verifier_sha256`` (the sha256 of
``calendar_exact.py``) and ``manifest_sha256`` (the sha256 of ``MANIFEST.json``), so a verdict is bound to the
exact verifier and data it was produced from.

Outputs are written only under ``--out-dir``: ``verdicts.jsonl`` (one row per item, mode, seed, arm),
``results.json`` (per-split pass rates, the paired block, and the pinned sha256s). Standard library only. The
item files are opened read-only. No bytecode is written next to this file. Proxies come from the environment
(``HTTP_PROXY``, ``HTTPS_PROXY``, ``NO_PROXY``), never from system settings. No token is read or sent.

Exit codes: 0 when every row was scored and none carries an HTTP error; 1 when any row has an HTTP error;
2 refused (bad arguments, unreadable or mismatched input, an output path that cannot be written); 130 when
interrupted. Nothing is written on a refusal.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
# The lane's sampler/scorer and its exact verifier live beside this file under pipeline/; put them on the path so
# the request shape, the retrying fetch, the bootstrap and the McNemar are the lane's own, not a copy.
sys.path.insert(0, os.path.join(_HERE, "pipeline"))

import sample_and_score as sas  # noqa: E402  request_body, build_completion, encode_json, fetch, bootstrap_ci95, mcnemar_exact_p
from calendar_exact import verify  # noqa: E402  the lane's exact verifier: verify(completion, item) -> 0|1

DATA_DIR = os.path.join(_HERE, "data", "calendar_exact_v1")
MANIFEST_NAME = "MANIFEST.json"
VERIFIER_NAME = "calendar_exact.py"
SPLITS = ("eval_seen", "eval_ood", "eval_canary")
DEFAULT_SEEDS = (42, 137, 2026)
GREEDY_SEED = 42
VERDICTS_NAME = "verdicts.jsonl"
RESULTS_NAME = "results.json"

Refused = sas.Refused
FetchError = sas.FetchError


# ---------------------------------------------------------------------------
# Generation configs: three sampled seeds plus greedy
# ---------------------------------------------------------------------------

def generation_configs(temperature: float, seeds, greedy: bool = True) -> list[dict]:
    """The (mode, temperature, seed) configs one arm is scored under: greedy first, then the sampled seeds.

    Greedy is ``temperature 0`` at ``GREEDY_SEED``; each sampled seed uses ``temperature``. The mode is kept
    beside the seed so greedy and the sampled run of the same seed number stay distinct pairs.
    """
    configs = []
    if greedy:
        configs.append({"mode": "greedy", "temperature": 0.0, "seed": GREEDY_SEED})
    for seed in seeds:
        configs.append({"mode": "sampled", "temperature": temperature, "seed": int(seed)})
    return configs


# ---------------------------------------------------------------------------
# The data: manifest, sha256 pinning, items
# ---------------------------------------------------------------------------

def sha256_of(path: str) -> str:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError as exc:
        raise Refused("cannot read %s: %s" % (path, exc)) from None


def load_manifest(data_dir: str) -> dict:
    path = os.path.join(data_dir, MANIFEST_NAME)
    if not os.path.isfile(path):
        raise Refused("the generated data manifest is missing: %s" % path)
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except ValueError as exc:
        raise Refused("the data manifest is not valid JSON (%s): %s" % (path, exc)) from None
    if not isinstance(manifest, dict) or not isinstance(manifest.get("splits"), dict):
        raise Refused("the data manifest has no splits block: %s" % path)
    return manifest


def verify_splits(data_dir: str, manifest: dict, splits) -> str:
    """Every split file's sha256 must equal the sha256 the manifest records for it; returns the manifest's own
    sha256. A missing file or a mismatch is a refusal, so a verdict is never produced from drifted data."""
    recorded = manifest["splits"]
    for split in splits:
        entry = recorded.get(split)
        if not isinstance(entry, dict) or "file" not in entry or "sha256" not in entry:
            raise Refused("the manifest records no usable entry for split %r" % split)
        path = os.path.join(data_dir, entry["file"])
        if not os.path.isfile(path):
            raise Refused("the split file is missing: %s" % path)
        actual = sha256_of(path)
        if actual != entry["sha256"]:
            raise Refused(
                "split %r does not match the generated manifest: file sha256 %s, manifest sha256 %s"
                % (split, actual, entry["sha256"])
            )
    return sha256_of(os.path.join(data_dir, MANIFEST_NAME))


def load_items(data_dir: str, split: str, manifest: dict) -> list[dict]:
    """The split's items, in file order. Each carries item_id, split, family, level, answer_type, gold, question."""
    entry = manifest["splits"][split]
    path = os.path.join(data_dir, entry["file"])
    items = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise Refused("%s line %d is not valid JSON: %s" % (path, number, exc)) from None
            for key in ("item_id", "split", "family", "level", "answer_type", "gold", "question"):
                if key not in item:
                    raise Refused("%s line %d is missing %r" % (path, number, key))
            items.append(item)
    if not items:
        raise Refused("split %r holds no items: %s" % (split, path))
    return items


# ---------------------------------------------------------------------------
# Scoring: one row per (item, config), then a whole arm
# ---------------------------------------------------------------------------

def score_row(item: dict, config: dict, url: str, model: str, settings: dict, timeout_s: float, fetch_fn) -> dict:
    """One verdict row: the sampled and scored reply, or the HTTP error. ``fetch_fn`` is injectable for tests."""
    seed = config["seed"]
    row_settings = dict(settings)
    row_settings["temperature"] = config["temperature"]
    body = sas.encode_json(sas.request_body(model, item["question"], row_settings, seed))
    started = time.perf_counter()
    reply, attempts, error = fetch_fn(url, body, timeout_s)
    latency = time.perf_counter() - started
    row = {
        "item_id": item["item_id"],
        "split": item["split"],
        "family": item["family"],
        "level": item["level"],
        "answer_type": item["answer_type"],
        "mode": config["mode"],
        "seed": seed,
        "temperature": config["temperature"],
        "pass": 0,
        "finish_reason": None,
        "content": "",
        "reasoning": "",
        "completion_tokens": None,
        "prompt_tokens": None,
        "latency_s": round(latency, 3),
        "http_error": error,
        "attempts": attempts,
    }
    if reply is not None:
        row["finish_reason"] = reply["finish_reason"]
        row["content"] = reply["content"]
        row["reasoning"] = reply["reasoning"]
        row["completion_tokens"] = reply["completion_tokens"]
        row["prompt_tokens"] = reply["prompt_tokens"]
        row["pass"] = verify(sas.build_completion(reply["reasoning"], reply["content"]), item)
    return row


def score_arm(items: list[dict], configs: list[dict], url: str, model: str, settings: dict, timeout_s: float, fetch_fn,
              *, workers: int = 1, arm: str | None = None) -> list[dict]:
    """Every (item, config) row of one arm, sorted by item_id then mode then seed. ``workers > 1`` scores the rows
    concurrently across a ThreadPoolExecutor (as_completed); ``arm`` is stamped on every row when given. The seven
    positional args stay backward-compatible; the sort makes the output deterministic regardless of completion order."""
    tasks = [(item, config) for item in items for config in configs]
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(score_row, item, config, url, model, settings, timeout_s, fetch_fn)
                       for item, config in tasks]
            rows = [future.result() for future in as_completed(futures)]
    else:
        rows = [score_row(item, config, url, model, settings, timeout_s, fetch_fn) for item, config in tasks]
    if arm is not None:
        for row in rows:
            row["arm"] = arm
    rows.sort(key=lambda row: (row["item_id"], row["mode"], row["seed"]))
    return rows


# ---------------------------------------------------------------------------
# Pairing: the adapter against the base, per split
# ---------------------------------------------------------------------------

def paired_stats(adapter_rows: list[dict], base_rows: list[dict]) -> dict:
    """The adapter's rows against the base's, over the same (item, mode, seed) pairs.

    ``gained`` is a pair the base failed and the adapter passed; ``lost`` the reverse. ``delta_mean`` is the mean
    pass difference over every pair; ``delta_ci95`` the item-level bootstrap over each item's mean difference;
    ``mcnemar_exact_p`` the two-sided exact binomial of gained against lost.
    """
    base = {(row["item_id"], row["mode"], row["seed"]): row["pass"] for row in base_rows}
    missing = [key for key in ((row["item_id"], row["mode"], row["seed"]) for row in adapter_rows) if key not in base]
    if missing:
        raise Refused("the base arm is missing %d pair(s) the adapter arm produced, e.g. %s" % (len(missing), missing[:3]))
    ids, differences = [], []
    position = {}
    for row in adapter_rows:
        item_id = row["item_id"]
        if item_id not in position:
            position[item_id] = len(ids)
            ids.append(item_id)
            differences.append([])
        differences[position[item_id]].append(row["pass"] - base[(item_id, row["mode"], row["seed"])])
    gained = sum(1 for item in differences for value in item if value == 1)
    lost = sum(1 for item in differences for value in item if value == -1)
    n_pairs = len(adapter_rows)
    means = [sum(item) / len(item) for item in differences]
    return {
        "n_pairs": n_pairs,
        "gained": gained,
        "lost": lost,
        "delta_mean": (gained - lost) / n_pairs,
        "delta_ci95": sas.bootstrap_ci95(means, [1] * len(means)),
        "mcnemar_exact_p": sas.mcnemar_exact_p(gained, lost),
    }


def pass_rate(rows: list[dict]) -> float:
    return sum(row["pass"] for row in rows) / len(rows) if rows else 0.0


def truncated_count(rows: list[dict]) -> int:
    """Rows whose reply hit the token cap (finish_reason == "length"), i.e. a truncated completion."""
    return sum(1 for row in rows if row["finish_reason"] == "length")


def _zero_paired() -> dict:
    """A degenerate paired block for a mode with no rows, so by_mode never divides by zero."""
    return {"n_pairs": 0, "gained": 0, "lost": 0, "delta_mean": 0.0, "delta_ci95": [0.0, 0.0], "mcnemar_exact_p": 1.0}


def by_mode_stats(adapter_rows: list[dict], base_rows: list[dict]) -> dict:
    """Per-mode pass rates and the paired block, for "greedy" and "sampled"."""
    out = {}
    for mode in ("greedy", "sampled"):
        a = [row for row in adapter_rows if row["mode"] == mode]
        b = [row for row in base_rows if row["mode"] == mode]
        out[mode] = {"base_pass": pass_rate(b), "adapter_pass": pass_rate(a),
                     "paired": paired_stats(a, b) if a else _zero_paired()}
    return out


def by_family_stats(adapter_rows: list[dict], base_rows: list[dict]) -> dict:
    """Per-family base_pass, adapter_pass and delta_mean (the mean pass difference over the family's pairs), sorted."""
    base_by_key = {(row["item_id"], row["mode"], row["seed"]): row["pass"] for row in base_rows}
    families = sorted({row["family"] for row in adapter_rows} | {row["family"] for row in base_rows})
    out = {}
    for family in families:
        a = [row for row in adapter_rows if row["family"] == family]
        b = [row for row in base_rows if row["family"] == family]
        diffs = [row["pass"] - base_by_key[(row["item_id"], row["mode"], row["seed"])]
                 for row in a if (row["item_id"], row["mode"], row["seed"]) in base_by_key]
        out[family] = {"base_pass": pass_rate(b), "adapter_pass": pass_rate(a),
                       "delta_mean": (sum(diffs) / len(diffs)) if diffs else 0.0}
    return out


# ---------------------------------------------------------------------------
# Results and the command line
# ---------------------------------------------------------------------------

def build_results(args, data_dir: str, manifest_sha256: str, per_split: dict) -> dict:
    """``results.json``: the per-split pass rates and paired blocks, with the pinned sha256s."""
    return {
        "task": "calendar_exact_v1",
        "base_model": args.base_model,
        "adapter_model": args.adapter_model,
        "base_url": args.base_url,
        "arguments": vars(args),
        "seeds": list(args.seeds),
        "greedy": args.greedy,
        "temperature": args.temperature,
        "manifest_sha256": manifest_sha256,
        "verifier_sha256": sha256_of(os.path.join(_HERE, "pipeline", VERIFIER_NAME)),
        "splits": per_split,
    }


def write_outputs(out_dir: str, verdicts: list[dict], results: dict) -> None:
    """Both files are written atomically (.tmp then os.replace), so a reader never sees a half-written file and an
    interruption leaves the last complete write intact for the job's cleanup() bucket sync to preserve."""
    os.makedirs(out_dir, exist_ok=True)
    verdict_path = os.path.join(out_dir, VERDICTS_NAME)
    results_path = os.path.join(out_dir, RESULTS_NAME)
    tmp_verdict = verdict_path + ".tmp"
    with open(tmp_verdict, "w", encoding="utf-8", newline="\n") as handle:
        for row in verdicts:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp_verdict, verdict_path)
    tmp_results = results_path + ".tmp"
    with open(tmp_results, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp_results, results_path)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ft-gemma paired eval: base vs LoRA adapter on calendar_exact_v1.")
    parser.add_argument("--base-url", required=True, help="the OpenAI-compatible endpoint, e.g. http://127.0.0.1:8000/v1")
    parser.add_argument("--out-dir", required=True, help="where verdicts.jsonl and results.json are written")
    parser.add_argument("--base-model", default="base", help="the served model name of the base arm")
    parser.add_argument("--adapter-model", default="adapter", help="the served LoRA module name of the adapter arm")
    parser.add_argument("--data-dir", default=DATA_DIR, help="the calendar_exact_v1 data folder")
    parser.add_argument("--splits", default=",".join(SPLITS), help="comma-separated splits to score")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS), help="comma-separated sampled seeds")
    parser.add_argument("--temperature", type=float, default=0.7, help="the sampled decoding temperature")
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--timeout", type=float, default=sas.DEFAULT_TIMEOUT_S)
    parser.add_argument("--no-greedy", action="store_true", help="skip the greedy config")
    parser.add_argument("--workers", type=int, default=32, help="concurrent scoring threads (>= 1); 1 scores sequentially")
    args = parser.parse_args(argv)
    args.seeds = tuple(int(seed) for seed in str(args.seeds).split(",") if seed.strip())
    args.split_names = tuple(name.strip() for name in str(args.splits).split(",") if name.strip())
    args.greedy = not args.no_greedy
    if not args.seeds:
        raise Refused("at least one seed is required")
    if not args.split_names:
        raise Refused("at least one split is required")
    if args.workers < 1:
        raise Refused("--workers must be >= 1")
    return args


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
        manifest = load_manifest(args.data_dir)
        manifest_sha256 = verify_splits(args.data_dir, manifest, args.split_names)
        configs = generation_configs(args.temperature, args.seeds, greedy=args.greedy)
        settings = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "max_tokens": args.max_tokens,
            "reasoning_effort": args.reasoning_effort,
        }
        url = args.base_url.rstrip("/") + "/chat/completions"
        per_split, verdicts = {}, []
        http_errors = 0

        def flush() -> None:
            results = build_results(args, args.data_dir, manifest_sha256, per_split)
            results["http_errors"] = http_errors
            write_outputs(args.out_dir, verdicts, results)

        for split in args.split_names:
            items = load_items(args.data_dir, split, manifest)
            base_rows = score_arm(items, configs, url, args.base_model, settings, args.timeout, sas.fetch,
                                  workers=args.workers, arm="base")
            adapter_rows = score_arm(items, configs, url, args.adapter_model, settings, args.timeout, sas.fetch,
                                     workers=args.workers, arm="adapter")
            verdicts.extend(base_rows)
            verdicts.extend(adapter_rows)
            http_errors += sum(1 for row in base_rows + adapter_rows if row["http_error"] is not None)
            per_split[split] = {
                "n_items": len(items),
                "n_configs": len(configs),
                "base_pass": pass_rate(base_rows),
                "adapter_pass": pass_rate(adapter_rows),
                "paired": paired_stats(adapter_rows, base_rows),
                "base_truncated": truncated_count(base_rows),
                "adapter_truncated": truncated_count(adapter_rows),
                "by_mode": by_mode_stats(adapter_rows, base_rows),
                "by_family": by_family_stats(adapter_rows, base_rows),
            }
            flush()  # preserve the finished split so cleanup()'s bucket sync keeps it on any interruption
        flush()  # the final complete write
    except Refused as exc:
        print("REFUSED: %s" % exc, file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    summary = {split: {"base_pass": block["base_pass"], "adapter_pass": block["adapter_pass"],
                       "delta_mean": block["paired"]["delta_mean"], "mcnemar_exact_p": block["paired"]["mcnemar_exact_p"]}
               for split, block in per_split.items()}
    print("EVAL_CALENDAR_V1 " + json.dumps({"splits": summary, "http_errors": http_errors}))
    return 1 if http_errors else 0


if __name__ == "__main__":
    sys.exit(main())