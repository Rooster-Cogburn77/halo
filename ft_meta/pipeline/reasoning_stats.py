"""to=self reasoning-length readback for eval verdicts — the reasoning-collapse watch.

Why ([OP], Dec 6, Stage-1 mid-run): Stage-1 trains on synthesized plans, ~60-65% of each supervised turn
verbatim boilerplate, and its train/eval loss collapses by step ~20. An SFT arm can therefore keep a
decent pass rate while quietly emitting a short canned plan instead of reasoning. Execution accuracy
alone would not show that. So every eval arm now reports, beside its pass rate: the mean/median
``to=self`` reasoning TOKEN length (exact, with the real tokenizer when one is given), the number of
stub rows, how pass rate varies with reasoning length, and sample traces.

Pure functions over verdict rows (the schema eval_model_cli.py writes: ``item_id``, ``seed``, ``suite``,
``passed``, ``reasoning_content``, ``content``, ``finish_reason``, ``usage``). Stdlib only; a tokenizer
is any object callable as ``tokenizer(text, add_special_tokens=False)["input_ids"]``.

CLI (offline, ``$0``):
    py reasoning_stats.py --arm base=verdicts.jsonl [--arm sft1=...] [--base NAME] [--model M --revision R] --out report.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

STUB_TOKENS = 20  # a to=self turn this short is not reasoning: the pinned plan boilerplate alone is longer
TERCILES = ("short", "mid", "long")
TRACE_CHARS = 400
# Measured on the Muse-Glimmer tokenizer (rehearsal, Dec 6): 10,534 chars -> 2,636 tokens.
CHARS_PER_TOKEN = 4.0


def _q(vals: list[float], q: float) -> float | None:
    """Nearest-rank quantile (p10/p90)."""
    if not vals:
        return None
    s = sorted(vals)
    return round(s[min(int(len(s) * q), len(s) - 1)], 2)


def _dist(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(sum(vals) / len(vals), 1),
        "median": round(float(statistics.median(vals)), 2),  # the true median, not the nearest-rank upper element
        "p10": _q(vals, 0.1),
        "p90": _q(vals, 0.9),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
    }


def _usage_tokens(row: dict, key: str) -> float | None:
    usage = row.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get(key), (int, float)):
        return float(usage[key])
    return None


def reasoning_tokens(row: dict, tokenizer=None) -> float | None:
    """Exact token count of the row's ``reasoning_content``; None without a tokenizer."""
    if tokenizer is None:
        return None
    text = row.get("reasoning_content") or ""
    return float(len(tokenizer(text, add_special_tokens=False)["input_ids"])) if text else 0.0


def summarize(rows: list[dict], tokenizer=None, *, samples: int = 3, label: str | None = None) -> dict:
    """Reasoning-length readback for one arm's verdict rows, overall and per suite."""
    out: dict = {"label": label, "exact_tokens": tokenizer is not None}
    if not rows:
        out["n"] = 0
        return out

    def block(group: list[dict]) -> dict:
        chars = [float(len(r.get("reasoning_content") or "")) for r in group]
        toks = [reasoning_tokens(r, tokenizer) for r in group] if tokenizer is not None else None
        content_chars = [float(len(r.get("content") or "")) for r in group]
        completion = [v for v in (_usage_tokens(r, "completion_tokens") for r in group) if v is not None]
        res: dict = {
            "n": len(group),
            "pass_rate": round(sum(1.0 for r in group if r.get("passed")) / len(group), 4),
            "reasoning_chars": _dist(chars),
            "reasoning_tokens_est_chars_over_4": _dist([c / CHARS_PER_TOKEN for c in chars]),
            "reasoning_tokens_exact": _dist(toks) if toks is not None else None,
            "content_chars": _dist(content_chars),
            "usage_completion_tokens": _dist(completion),
            "empty_reasoning_rows": sum(1 for c in chars if c == 0),
            "finish_reason_length": sum(1 for r in group if r.get("finish_reason") == "length"),
        }
        if toks is not None:
            res["stub_rows_le_tokens"] = {str(STUB_TOKENS): sum(1 for t in toks if t <= STUB_TOKENS)}
            res["stub_share"] = round(sum(1 for t in toks if t <= STUB_TOKENS) / len(toks), 4)
            # Terciles by RANK (stable order = the rows' own): value-based edges collapse a tercile whenever
            # lengths tie at an edge, which is exactly the stub case this watch exists for.
            by: dict[str, list[float]] = defaultdict(list)
            toks_by: dict[str, list[float]] = defaultdict(list)
            order = sorted(range(len(toks)), key=lambda i: (toks[i], i))
            for rank, i in enumerate(order):
                name = TERCILES[min(rank * 3 // len(order), 2)]
                by[name].append(1.0 if group[i].get("passed") else 0.0)
                toks_by[name].append(toks[i])
            res["pass_rate_by_reasoning_tercile"] = {k: round(sum(v) / len(v), 4) for k, v in sorted(by.items()) if v}
            res["reasoning_tokens_mean_by_tercile"] = {k: round(sum(v) / len(v), 1) for k, v in sorted(toks_by.items()) if v}
        return res

    out.update(block(rows))
    suites: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        suites[str(r.get("suite"))].append(r)
    out["by_suite"] = {s: block(g) for s, g in sorted(suites.items())}

    # sample traces: the shortest (where a stub shows first) and the rows nearest the median
    def trace(r: dict) -> dict:
        text = r.get("reasoning_content") or ""
        return {
            "item_id": r.get("item_id"),
            "seed": r.get("seed"),
            "suite": r.get("suite"),
            "passed": bool(r.get("passed")),
            "reasoning_chars": len(text),
            "reasoning_tokens_exact": reasoning_tokens(r, tokenizer) if tokenizer is not None else None,
            "reasoning_head": text[:TRACE_CHARS],
        }

    ranked = sorted(rows, key=lambda r: (len(r.get("reasoning_content") or ""), str(r.get("item_id"))))
    med = statistics.median([len(r.get("reasoning_content") or "") for r in rows])
    near = sorted(rows, key=lambda r: (abs(len(r.get("reasoning_content") or "") - med), str(r.get("item_id"))))
    out["sample_traces_shortest"] = [trace(r) for r in ranked[:samples]]
    out["sample_traces_median"] = [trace(r) for r in near[:samples]]
    return out


def paired_vs_base(arm: list[dict], base: list[dict], tokenizer=None) -> dict:
    """Per (item_id, seed): how the arm's reasoning length and verdict moved against the base arm."""
    base_by = {(r.get("item_id"), r.get("seed")): r for r in base}
    ratios, shrunk, kept = [], [], []
    for r in arm:
        b = base_by.get((r.get("item_id"), r.get("seed")))
        if b is None:
            continue
        a_t = reasoning_tokens(r, tokenizer) if tokenizer is not None else float(len(r.get("reasoning_content") or ""))
        b_t = reasoning_tokens(b, tokenizer) if tokenizer is not None else float(len(b.get("reasoning_content") or ""))
        if b_t > 0:
            ratios.append(a_t / b_t)
        bucket = shrunk if (b_t > 0 and a_t < 0.5 * b_t) else kept
        bucket.append((1.0 if r.get("passed") else 0.0) - (1.0 if b.get("passed") else 0.0))
    if not ratios:
        return {"n_pairs": 0}

    def rate(vals):
        return round(sum(vals) / len(vals), 4) if vals else None

    return {
        "n_pairs": len(ratios),
        "length_unit": "tokens" if tokenizer is not None else "chars",
        "reasoning_length_ratio_arm_over_base": _dist([round(x, 3) for x in ratios]),
        "share_items_reasoning_halved": round(sum(1 for x in ratios if x < 0.5) / len(ratios), 4),
        "share_items_reasoning_under_quarter": round(sum(1 for x in ratios if x < 0.25) / len(ratios), 4),
        "pass_delta_when_reasoning_halved": {"n": len(shrunk), "delta": rate(shrunk)},
        "pass_delta_when_reasoning_kept": {"n": len(kept), "delta": rate(kept)},
    }


def load_verdicts(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="to=self reasoning-length readback over eval verdicts.")
    ap.add_argument("--arm", action="append", required=True, metavar="NAME=verdicts.jsonl")
    ap.add_argument("--base", default=None, help="arm NAME used as the base for paired comparisons")
    ap.add_argument("--model", default=None, help="tokenizer source for EXACT token counts (optional)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    tokenizer = None
    note = None
    if args.model:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        except Exception as exc:  # exact tokens are a refinement; the readback still reports chars
            note = f"tokenizer unavailable ({type(exc).__name__}: {exc}); reporting chars only"
    arms = {}
    for spec in args.arm:
        name, _, path = spec.partition("=")
        arms[name] = load_verdicts(path)
    report = {
        "exact_tokens": tokenizer is not None,
        "note": note,
        "stub_definition": f"reasoning <= {STUB_TOKENS} tokens",
        "arms": {name: summarize(rows, tokenizer, samples=args.samples, label=name) for name, rows in arms.items()},
    }
    if args.base and args.base in arms:
        report["paired_vs_base"] = {
            name: paired_vs_base(rows, arms[args.base], tokenizer)
            for name, rows in arms.items()
            if name != args.base
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    for name, s in report["arms"].items():
        head = {k: s.get(k) for k in ("n", "pass_rate", "reasoning_tokens_exact", "stub_share", "pass_rate_by_reasoning_tercile", "empty_reasoning_rows", "finish_reason_length")}
        print(f"REASONING_STATS {name}: {json.dumps(head, sort_keys=True)}")
    if "paired_vs_base" in report:
        print("PAIRED_VS_BASE:", json.dumps(report["paired_vs_base"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
