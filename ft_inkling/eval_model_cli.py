"""Score a model on the policy-adjudication splits, strictly, and compare arms item by item.

    python ft_inkling/eval_model_cli.py run --engine transformers:<model>[:<adapter>] --data /tmp/ft_inkling/data \
        --splits eval_seen,eval_ood,counterfactual,canary --seeds 42,137,2026 --out-dir /tmp/ft_inkling/eval/base
    python ft_inkling/eval_model_cli.py summarize --base <dir> --trained <dir> --out <summary.json>

`run` decodes each case once greedy and once per sampled seed, scores every reply with the task's verifier, and writes
verdicts.jsonl, summary.json and a MANIFEST.json naming the sha256 of each. A reply is the turn's `<|content_text|>`
channel (reply_channels.py): the thinking is recorded beside it and never scored. Each batch is timed, and each verdict
carries its thinking, its tokens and whether the cap cut it, which is what a cap and a time budget are set from. The
engine is loaded by name: the only one, `transformers`, is engine_transformers.py and needs the Halo image, since no
rollout server serves Inkling-2-Mini and generation runs in-process. `summarize` pairs arms on item ids and reports the
trained-minus-base pass rate per split with a paired bootstrap over items and an exact McNemar test on the seed-averaged
verdicts. Nothing here decides a pass: the task's verifier does.
"""

# A command-line tool: its printed output is the product.
# ruff: noqa: T201

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from ft_inkling import adjudicate_v1 as task  # noqa: E402
from ft_inkling import reply_channels  # noqa: E402

SCHEMA = "ft-inkling/eval-v2"
SPLITS = ("eval_seen", "eval_ood", "counterfactual", "canary")
BOOTSTRAP = 10_000


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_lf(path: Path, text: str) -> None:
    assert "\r" not in text, f"{path.name} carries CR bytes"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def load_cases(data: Path, split: str) -> list[dict]:
    """One split, held to the sha256 its MANIFEST records when there is one."""
    path = data / f"{split}.jsonl"
    manifest = data / "MANIFEST.json"
    if manifest.is_file():
        expected = json.loads(manifest.read_text(encoding="utf-8"))["files"][f"{split}.jsonl"]["sha256"]
        assert sha256_file(path) == expected, f"{path.name} is not the file the MANIFEST recorded"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def take_slice(cases: list[dict], count: int | None) -> list[dict]:
    """At most `count` cases of a split, evenly spaced over it and always the same ones: a small decode that stands
    for the whole split instead of for its first rows. A split of twins gives whole pairs: the counterfactual
    falsifier is a flip rate on pairs, and half a pair measures nothing."""
    if count is None or count >= len(cases):
        return cases
    twin_positions = [index for index, case in enumerate(cases) if case.get("twin_of")]
    if twin_positions:  # pairs sit adjacently: the base case, then its twin
        starts = sorted(index - 1 for index in twin_positions)
        wanted = max(1, count // 2)
        stride = len(starts) / wanted
        picked = sorted({index for k in range(wanted) for index in (int(k * stride), int(k * stride) + 1) if 0 <= index < len(cases)})
        return [cases[index] for index in picked][:count]
    picked = sorted({(index * len(cases)) // count for index in range(count)})
    return [cases[index] for index in picked] if len(picked) == count else cases[:count]


def parse_slices(text: str) -> dict[str, int]:
    """`eval_seen:16,counterfactual:8`: how many cases of each split to decode. Anything else is refused here."""
    out: dict[str, int] = {}
    for item in filter(None, (part.strip() for part in text.split(","))):
        name, found, number = item.partition(":")
        if not found or not number.isdigit() or int(number) < 1 or name in out:
            raise SystemExit(f"--slice wants <split>:<count> items; got {item!r}")
        out[name] = int(number)
    return out


def load_engine(spec: str, *, reasoning_effort: str | None = None):
    """`<module>[:<model>[:<adapter>]]`: the module sits beside this file and is imported only here."""
    name, _, rest = spec.partition(":")
    module = importlib.import_module(f"engine_{name}")
    model, _, adapter = rest.partition(":")
    assert model, "the engine needs a model"
    if reasoning_effort is None:
        return module.Engine(model, adapter or None)
    return module.Engine(model, adapter or None, reasoning_effort=reasoning_effort)


def batched(items: list, size: int) -> list[list]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def cut(reply: str) -> str:
    """A reply up to and including its first closing answer tag, whichever engine produced it."""
    reply = reply.strip()
    return reply[: reply.index(task.ANSWER_END) + len(task.ANSWER_END)] if task.ANSWER_END in reply else reply


def evaluate(
    engine, cases: list[dict], *, seeds: list[int], max_new_tokens: int, batch_size: int, log=print
) -> list[dict]:
    """One verdict per case and mode: greedy first, then each sampled seed. The same batches in the same order.

    Every verdict carries the seconds of the batch it was decoded in. When the engine records its decodes (`traces`,
    one record per prompt: engine_transformers.py), the thinking, the tokens and the cap's reach come along."""
    prompts = engine.prompts(cases)
    verdicts = []
    calls = 0
    for mode, seed in [("greedy", None)] + [("sampled", value) for value in seeds]:
        for batch in batched(list(zip(cases, prompts, strict=True)), batch_size):
            started = time.perf_counter()
            replies = engine.generate([prompt for _, prompt in batch], seed=seed, max_new_tokens=max_new_tokens)
            seconds = round(time.perf_counter() - started, 3)
            assert len(replies) == len(batch)
            traces = getattr(engine, "traces", None)
            records = traces if isinstance(traces, list) and len(traces) == len(batch) else [{}] * len(batch)
            tokens = [record["new_tokens"] for record in records if "new_tokens" in record]
            # Said as it happens, so a run stopped at its cap still leaves every batch's clock and count in the log.
            log(
                f"   batch {calls + 1} ({mode}): {len(batch)} cases in {seconds:.1f} s"
                + (
                    f", {sum(tokens)} new tokens, {sum(bool(record['capped']) for record in records if 'capped' in record)} at the cap"
                    if tokens
                    else ""
                )
            )
            for (case, _), reply, record in zip(batch, replies, records, strict=True):
                verdict = task.score(case, cut(reply))
                verdicts.append(
                    {
                        "id": case["id"],
                        "family": case["family"],
                        "mode": mode,
                        "seed": seed,
                        "reply": reply,
                        "batch_index": calls,
                        "batch_seconds": seconds,
                        **{key: value for key, value in record.items() if key != "reply"},
                        **verdict,
                    }
                )
            calls += 1
        done = sum(v["mode"] == mode for v in verdicts)
        log(
            f"   {mode}{' seed ' + str(seed) if seed is not None else ''}: {done} cases, pass rate {mean_pass([v for v in verdicts if v['mode'] == mode]):.3f}"
        )
    return verdicts


def mean_pass(verdicts: list[dict]) -> float:
    return sum(v["pass"] for v in verdicts) / len(verdicts) if verdicts else 0.0


def rates(verdicts: list[dict]) -> dict:
    out: dict = {}
    for mode in ("greedy", "sampled"):
        chosen = [v for v in verdicts if v["mode"] == mode]
        if chosen:
            out[mode] = {"n": len(chosen), "pass_rate": round(mean_pass(chosen), 4), "by_reason": reasons(chosen)}
    return out


def reasons(verdicts: list[dict]) -> dict:
    counts: dict = {}
    for verdict in verdicts:
        if not verdict["pass"]:
            counts[verdict["reason"]] = counts.get(verdict["reason"], 0) + 1
    return dict(sorted(counts.items()))


def decode_stats(verdicts: list[dict]) -> dict:
    """What the decodes cost and how far the cap reached: the numbers a cap and a time budget are set from."""
    seconds: dict[int, float] = {}
    for verdict in verdicts:
        seconds[verdict["batch_index"]] = verdict["batch_seconds"]
    out: dict = {"batches": len(seconds), "seconds": round(sum(seconds.values()), 1)}
    recorded = [verdict for verdict in verdicts if "new_tokens" in verdict]
    if not recorded:
        return out  # an engine that records nothing of its decodes: the clock is all there is
    by_mode = {}
    for mode in sorted({verdict["mode"] for verdict in recorded}):
        chosen = [verdict for verdict in recorded if verdict["mode"] == mode]
        tokens = [verdict["new_tokens"] for verdict in chosen]
        by_mode[mode] = {
            "n": len(chosen),
            "capped": int(sum(verdict["capped"] for verdict in chosen)),
            "empty_reply": int(sum(verdict["reply"] == "" for verdict in chosen)),
            "new_tokens": {
                "median": reply_channels.quantile(tokens, 0.5),
                "p90": reply_channels.quantile(tokens, 0.9),
                "max": max(tokens),
                "total": sum(tokens),
            },
            "thinking_chars_median": reply_channels.quantile([len(verdict["thinking"]) for verdict in chosen], 0.5),
            "content_chars_median": reply_channels.quantile([len(verdict["reply"]) for verdict in chosen], 0.5),
        }
    total = sum(verdict["new_tokens"] for verdict in recorded)
    out["by_mode"] = by_mode
    out["generated_tokens_per_second"] = round(total / out["seconds"], 2) if out["seconds"] else None
    return out


def summarize_run(cases: list[dict], verdicts: list[dict], spec: str, seeds: list[int], max_new_tokens: int) -> dict:
    by_family: dict = {}
    for family in sorted({case["family"] for case in cases}):
        greedy = [v for v in verdicts if v["family"] == family and v["mode"] == "greedy"]
        by_family[family] = {"n": len(greedy), "greedy_pass_rate": round(mean_pass(greedy), 4)}
    pairs = [case["id"][:-1] for case in cases if case.get("twin_of")]
    both = [
        pair
        for pair in pairs
        if all(
            any(v["id"] == name and v["mode"] == "greedy" and v["pass"] for v in verdicts)
            for name in (pair, pair + "t")
        )
    ]
    return {
        "schema": SCHEMA,
        "engine": spec,
        "seeds": seeds,
        "max_new_tokens": max_new_tokens,
        "cases": len(cases),
        "rates": rates(verdicts),
        "greedy_by_family": by_family,
        "counterfactual_pairs_both_right_greedy": {"n": len(pairs), "both_right": len(both)} if pairs else None,
        "decode": decode_stats(verdicts),
    }


def item_means(verdicts: list[dict], mode: str) -> dict[str, float]:
    """Pass fraction per item id over the verdicts of one mode."""
    sums: dict = {}
    for verdict in verdicts:
        if verdict["mode"] == mode:
            sums.setdefault(verdict["id"], []).append(verdict["pass"])
    return {name: sum(values) / len(values) for name, values in sums.items()}


def bootstrap_ci(deltas: list[float], seed: int = 2026) -> list[float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(deltas) for _ in deltas) / len(deltas) for _ in range(BOOTSTRAP))
    return [round(means[int(0.025 * BOOTSTRAP)], 4), round(means[int(0.975 * BOOTSTRAP) - 1], 4)]


def mcnemar_exact(base: dict[str, float], trained: dict[str, float]) -> tuple[int, int, float]:
    """(items only the trained arm passes), (items only the base passes), and the two-sided exact binomial p."""
    only_trained = sum(1 for name, value in base.items() if value < 0.5 and trained[name] >= 0.5)
    only_base = sum(1 for name, value in base.items() if value >= 0.5 and trained[name] < 0.5)
    total = only_trained + only_base
    tail = sum(math.comb(total, k) for k in range(min(only_trained, only_base) + 1)) / 2**total if total else 1.0
    return only_trained, only_base, round(min(1.0, 2 * tail), 6)


def compare(base: list[dict], trained: list[dict]) -> dict:
    out: dict = {}
    for split in sorted({v["split"] for v in base}):
        rows = {}
        for mode in ("greedy", "sampled"):
            mine, theirs = (
                item_means([v for v in base if v["split"] == split], mode),
                item_means([v for v in trained if v["split"] == split], mode),
            )
            assert sorted(mine) == sorted(theirs), f"{split}/{mode}: the two arms scored different items"
            if not mine:
                continue
            deltas = [theirs[name] - mine[name] for name in sorted(mine)]
            mean = sum(deltas) / len(deltas)
            rows[mode] = {
                "n": len(deltas),
                "base_pass_rate": round(sum(mine.values()) / len(mine), 4),
                "trained_pass_rate": round(sum(theirs.values()) / len(theirs), 4),
                "delta": round(mean, 4),
                "delta_ci95_bootstrap": bootstrap_ci(deltas),
                "mcnemar_exact": dict(
                    zip(("trained_only_passes", "base_only_passes", "p"), mcnemar_exact(mine, theirs), strict=True)
                ),
            }
        out[split] = rows
    return out


def write_manifest(out_dir: Path, names: list[str]) -> None:
    write_lf(
        out_dir / "MANIFEST.json",
        json.dumps(
            {
                "schema": SCHEMA,
                "sha256": {
                    name: {"bytes": (out_dir / name).stat().st_size, "sha256": sha256_file(out_dir / name)}
                    for name in names
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )


def cmd_run(args) -> int:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = (
        load_engine(args.engine)
        if args.reasoning_effort is None
        else load_engine(args.engine, reasoning_effort=args.reasoning_effort)
    )
    seeds = [int(value) for value in args.seeds.split(",") if value]
    slices = parse_slices(args.slice)
    everything, summary = (
        [],
        {
            "schema": SCHEMA,
            "engine": args.engine,
            "seeds": seeds,
            "max_new_tokens": args.max_new_tokens,
            "reasoning_effort": args.reasoning_effort or reply_channels.TEMPLATE_DEFAULT_EFFORT,
            "slice": slices,
            "splits": {},
        },
    )
    for split in args.splits.split(","):
        print(f"== {split}")
        cases = take_slice(load_cases(args.data, split), slices.get(split))
        verdicts = evaluate(engine, cases, seeds=seeds, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size)
        everything += [dict(verdict, split=split) for verdict in verdicts]
        summary["splits"][split] = summarize_run(cases, verdicts, args.engine, seeds, args.max_new_tokens)
        # Written after every split: a run stopped at its cap keeps the splits that completed, against their manifest.
        everything.sort(key=lambda v: (v["split"], v["id"], v["mode"], v["seed"] or -1))
        write_lf(out_dir / "verdicts.jsonl", "".join(json.dumps(v, sort_keys=True) + "\n" for v in everything))
        write_lf(out_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
        write_manifest(out_dir, ["verdicts.jsonl", "summary.json"])
    print(
        json.dumps(
            {split: {"rates": rows["rates"], "decode": rows["decode"]} for split, rows in summary["splits"].items()},
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def cmd_summarize(args) -> int:
    arms = {}
    for label, folder in (("base", args.base), ("trained", args.trained)):
        manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
        assert sha256_file(folder / "verdicts.jsonl") == manifest["sha256"]["verdicts.jsonl"]["sha256"], (
            f"{label}: verdicts.jsonl is not the file its MANIFEST recorded"
        )
        arms[label] = [
            json.loads(line)
            for line in (folder / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    report = {
        "schema": SCHEMA,
        "kind": "paired-comparison",
        "base": str(args.base),
        "trained": str(args.trained),
        "splits": compare(arms["base"], arms["trained"]),
    }
    write_lf(args.out, json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report["splits"], indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Score and compare arms on the policy-adjudication task.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--engine", required=True, help="<module>[:<model>[:<adapter>]]")
    run.add_argument("--data", type=Path, required=True)
    run.add_argument("--splits", default=",".join(SPLITS))
    run.add_argument("--seeds", default="42,137,2026")
    run.add_argument("--max-new-tokens", type=int, default=160)
    run.add_argument("--batch-size", type=int, default=16)
    run.add_argument(
        "--reasoning-effort",
        choices=reply_channels.EFFORTS,
        default=None,
        help="the chat template's thinking-effort level for every prompt; unset, the release's own default (0.9)",
    )
    run.add_argument(
        "--slice",
        default="",
        help="<split>:<count>[,...]: at most count cases of that split, evenly spaced over it; a whole split otherwise",
    )
    run.add_argument("--out-dir", type=Path, required=True)
    add = sub.add_parser("summarize")
    add.add_argument("--base", type=Path, required=True)
    add.add_argument("--trained", type=Path, required=True)
    add.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    return cmd_run(args) if args.command == "run" else cmd_summarize(args)


if __name__ == "__main__":
    sys.exit(main())
