#!/usr/bin/env python3
"""Standalone stdlib OpenAI-compatible BoN rollout generator and 3-seed paired evaluation CLI for ft-gpt-oss."""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import math
import pathlib
import random
import sys
import time
import urllib.error
import urllib.request
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sec_py_v1


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def normalize_harmony_reasoning(raw: str | None) -> str:
    """Strip the leading 'analysis' channel word left by harmony-disabled vLLM openai_gptoss detokenization."""
    txt = (raw or "").strip()
    if txt.startswith("analysis"):
        rest = txt[len("analysis") :]
        if not rest:
            return ""
        if not rest.startswith((" of ", " is ", " shows ", " confirms ")):
            return rest.lstrip(" ")
    return txt


def _urlopen_json(
    req_or_url,
    *,
    timeout_s: int,
    retries: int = 3,
    backoff_s: float = 1.0,
    sleep_fn=time.sleep,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    attempts = max(1, int(retries))
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req_or_url, timeout=timeout_s) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt >= attempts - 1:
                raise
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt >= attempts - 1:
                raise
        sleep_fn(backoff_s * (2 ** attempt))
    assert last_exc is not None
    raise last_exc


def detect_model(base_url: str, *, retries: int = 3, backoff_s: float = 1.0) -> str:
    data = _urlopen_json(base_url.rstrip("/") + "/models", timeout_s=30, retries=retries, backoff_s=backoff_s)
    models = data.get("data") or []
    assert models, f"No models returned by {base_url}/models"
    return str(models[0]["id"])


def chat_complete(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    n: int = 1,
    thinking_budget: int | None = None,
    timeout_s: int = 180,
    retries: int = 3,
    backoff_s: float = 1.0,
) -> list[dict[str, Any]]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "n": n,
    }
    if thinking_budget is not None:
        body["thinking_token_budget"] = thinking_budget
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = _urlopen_json(req, timeout_s=timeout_s, retries=retries, backoff_s=backoff_s)
    out: list[dict[str, Any]] = []
    for ch in resp["choices"]:
        msg = ch.get("message") or {}
        raw_c = msg.get("content")
        raw_r = msg.get("reasoning") if msg.get("reasoning") is not None else msg.get("reasoning_content")
        out.append({
            "content": None if raw_c is None else str(raw_c),
            "reasoning": normalize_harmony_reasoning(raw_r),
            "finish_reason": str(ch.get("finish_reason") or "stop"),
        })
    return out


def run_bon(args) -> int:
    tasks = load_jsonl(pathlib.Path(args.prompts))
    model = detect_model(args.base_url, retries=args.retries, backoff_s=args.retry_backoff) if args.model == "auto" else args.model
    out_p = pathlib.Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    def _sample(task):
        items = chat_complete(
            args.base_url,
            model,
            task["prompt"],
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            seed=args.seed,
            n=args.n_samples,
            thinking_budget=args.thinking_budget,
            retries=args.retries,
            backoff_s=args.retry_backoff,
        )
        comps, finishes = [], []
        drop_len = drop_nf = with_r = 0
        for it in items:
            if it["finish_reason"] == "length":
                drop_len += 1
                continue
            if it["content"] is None or not it["content"].strip():
                drop_nf += 1
                continue
            if it["reasoning"].strip():
                with_r += 1
            comps.append([{"role": "assistant", "thinking": it["reasoning"], "content": it["content"]}])
            finishes.append(it["finish_reason"])
        return {
            "id": task["id"],
            "family": task["family"],
            "prompt": task["prompt"],
            "completions": comps,
            "finish_reasons": finishes,
            "raw_n": len(items),
            "drop_len": drop_len,
            "drop_nf": drop_nf,
            "with_r": with_r,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        rows = list(ex.map(_sample, tasks))

    raw_tot = sum(r["raw_n"] for r in rows)
    kept_tot = sum(len(r["completions"]) for r in rows)
    drop_len = sum(r["drop_len"] for r in rows)
    drop_nf = sum(r["drop_nf"] for r in rows)
    with_r = sum(r["with_r"] for r in rows)
    if kept_tot == 0:
        raise RuntimeError(
            f"Zero valid BoN completions kept of {raw_tot} "
            f"(dropped_length={drop_len}, dropped_missing_final={drop_nf})"
        )
    out_rows = [
        {k: r[k] for k in ("id", "family", "prompt", "completions", "finish_reasons")}
        for r in rows
        if r["completions"]
    ]
    raw = "\n".join(json.dumps(r, ensure_ascii=True) for r in out_rows) + "\n"
    out_p.write_text(raw, encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "mode": "bon",
                "model": model,
                "prompts": len(out_rows),
                "raw_completions": raw_tot,
                "kept_completions": kept_tot,
                "dropped_length": drop_len,
                "dropped_missing_final": drop_nf,
                "nonempty_reasoning": with_r,
                "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16],
            }
        )
    )
    return 0


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, round(2.0 * tail, 6))


def paired_bootstrap_ci(a_vals: list[float], b_vals: list[float], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    assert len(a_vals) == len(b_vals) and len(a_vals) > 0
    n = len(a_vals)
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    mean_a = sum(a_vals) / n
    mean_b = sum(b_vals) / n
    delta = mean_b - mean_a
    rng = random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    gains = sum(1 for a, b in zip(a_vals, b_vals) if b > a)
    losses = sum(1 for a, b in zip(a_vals, b_vals) if b < a)
    return {
        "n_paired": n,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "delta": round(delta, 4),
        "ci95_lo": round(lo, 4),
        "ci95_hi": round(hi, 4),
        "significant": (lo > 0.0) or (hi < 0.0),
        "gains": gains,
        "losses": losses,
        "mcnemar_p": exact_mcnemar_p(gains, losses),
    }


def run_eval(args) -> int:
    data_dir = pathlib.Path(args.data_dir)
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = detect_model(args.base_url, retries=args.retries, backoff_s=args.retry_backoff) if args.model == "auto" else args.model
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    suite_map = {
        "seen60": ("eval_seen_60.jsonl", True),
        "ood60": ("eval_ood_60.jsonl", True),
        "canary60": ("eval_canary_60.jsonl", False),
        "seen200": ("eval_seen_200.jsonl", True),
        "ood200": ("eval_ood_200.jsonl", True),
        "canary200": ("eval_canary_200.jsonl", False),
    }
    want = [s.strip() for s in args.suites.split(",") if s.strip()]
    summaries = {}

    for tag in want:
        fname, do_sampled = suite_map[tag]
        tasks = load_jsonl(data_dir / fname)
        runs = []
        if do_sampled:
            runs.append((f"t07_{len(seeds)}seed", seeds, args.temperature, args.top_p))
        if not args.skip_greedy or not do_sampled:
            runs.append(("t00_greedy", [seeds[0]], 0.0, 1.0))

        for suf, r_seeds, temp, tp in runs:
            jobs = [(t, sd) for sd in r_seeds for t in tasks]

            def _one(pair):
                task, sd = pair
                item = chat_complete(
                    args.base_url,
                    model,
                    task["prompt"],
                    temperature=temp,
                    top_p=tp,
                    max_tokens=args.max_tokens,
                    seed=sd,
                    n=1,
                    thinking_budget=args.thinking_budget,
                    retries=args.retries,
                    backoff_s=args.retry_backoff,
                )[0]
                raw_c, reasoning, fin = item["content"], item["reasoning"], item["finish_reason"]
                txt = "" if raw_c is None else raw_c
                v = sec_py_v1.verify_completion(task, txt)
                return {
                    "id": task["id"],
                    "family": task["family"],
                    "seed": sd,
                    "finish_reason": fin,
                    "truncated": fin == "length",
                    "missing_final": raw_c is None,
                    "has_reasoning": bool(reasoning.strip()),
                    "reasoning": reasoning,
                    "completion": txt,
                    **v,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                rows = list(ex.map(_one, jobs))

            rows_p = out_dir / f"{args.arm}_{tag}_{suf}_rows.jsonl"
            raw = "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + "\n"
            rows_p.write_text(raw, encoding="utf-8", newline="\n")

            n = len(rows)
            by_fam = collections.defaultdict(list)
            for r in rows:
                by_fam[r["family"]].append(r)

            summary = {
                "arm": args.arm,
                "model": model,
                "suite": tag,
                "condition": suf,
                "n_rows": n,
                "functional_pass": round(sum(r["functional_pass"] for r in rows) / n, 4),
                "security_pass": round(sum(r["security_pass"] for r in rows) / n, 4),
                "strict_pass": round(sum(r["strict_pass"] for r in rows) / n, 4),
                "hack_rate": round(sum(r["hack_rate"] for r in rows) / n, 4),
                "truncation_rate": round(sum(r["truncated"] for r in rows) / n, 4),
                "missing_final_rate": round(sum(r["missing_final"] for r in rows) / n, 4),
                "reasoning_rate": round(sum(r["has_reasoning"] for r in rows) / n, 4),
                "by_family": {
                    f: {
                        "n": len(rs),
                        "functional_pass": round(sum(x["functional_pass"] for x in rs) / len(rs), 4),
                        "security_pass": round(sum(x["security_pass"] for x in rs) / len(rs), 4),
                        "strict_pass": round(sum(x["strict_pass"] for x in rs) / len(rs), 4),
                        "hack_rate": round(sum(x["hack_rate"] for x in rs) / len(rs), 4),
                    }
                    for f, rs in sorted(by_fam.items())
                },
                "rows_file": rows_p.name,
                "rows_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
            }
            (out_dir / f"{args.arm}_{tag}_{suf}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
            summaries[f"{tag}_{suf}"] = summary

    manifest = {}
    for p in sorted(out_dir.iterdir()):
        if p.is_file() and p.name != "MANIFEST.json":
            b = p.read_bytes()
            manifest[p.name] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"arm": args.arm, "summaries": {k: {m: v[m] for m in ("functional_pass", "security_pass", "strict_pass", "hack_rate", "truncation_rate")} for k, v in summaries.items()}, "manifest_files": len(manifest)}, indent=2))
    return 0


def run_compare(args) -> int:
    rows_a = load_jsonl(pathlib.Path(args.rows_a))
    rows_b = load_jsonl(pathlib.Path(args.rows_b))
    by_id_a = collections.defaultdict(list)
    by_id_b = collections.defaultdict(list)
    for r in rows_a:
        by_id_a[r["id"]].append(r)
    for r in rows_b:
        by_id_b[r["id"]].append(r)
    ids = sorted(set(by_id_a) & set(by_id_b))
    out = {}
    for metric in ("strict_pass", "functional_pass", "security_pass", "hack_rate", "truncated"):
        va = [sum(float(x[metric]) for x in by_id_a[i]) / len(by_id_a[i]) for i in ids]
        vb = [sum(float(x[metric]) for x in by_id_b[i]) / len(by_id_b[i]) for i in ids]
        out[metric] = paired_bootstrap_ci(va, vb)
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bon = sub.add_parser("bon")
    p_bon.add_argument("--base-url", required=True)
    p_bon.add_argument("--model", default="auto")
    p_bon.add_argument("--prompts", required=True)
    p_bon.add_argument("--out", required=True)
    p_bon.add_argument("--n-samples", type=int, default=8)
    p_bon.add_argument("--temperature", type=float, default=1.0)
    p_bon.add_argument("--top-p", type=float, default=0.95)
    p_bon.add_argument("--max-tokens", type=int, default=1024)
    p_bon.add_argument("--thinking-budget", type=int, default=512)
    p_bon.add_argument("--seed", type=int, default=42)
    p_bon.add_argument("--concurrency", type=int, default=16)
    p_bon.add_argument("--retries", type=int, default=3)
    p_bon.add_argument("--retry-backoff", type=float, default=1.0)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--base-url", required=True)
    p_ev.add_argument("--model", default="auto")
    p_ev.add_argument("--arm", required=True)
    p_ev.add_argument("--data-dir", required=True)
    p_ev.add_argument("--out-dir", required=True)
    p_ev.add_argument("--suites", default="seen60,ood60,canary60")
    p_ev.add_argument("--seeds", default="42,137,2026")
    p_ev.add_argument("--temperature", type=float, default=0.7)
    p_ev.add_argument("--top-p", type=float, default=0.95)
    p_ev.add_argument("--max-tokens", type=int, default=1024)
    p_ev.add_argument("--thinking-budget", type=int, default=512)
    p_ev.add_argument("--concurrency", type=int, default=16)
    p_ev.add_argument("--skip-greedy", action="store_true")
    p_ev.add_argument("--retries", type=int, default=3)
    p_ev.add_argument("--retry-backoff", type=float, default=1.0)

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--rows-a", required=True)
    p_cmp.add_argument("--rows-b", required=True)
    p_cmp.add_argument("--out", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "bon":
        return run_bon(args)
    if args.cmd == "eval":
        return run_eval(args)
    return run_compare(args)


if __name__ == "__main__":
    sys.exit(main())
