"""Day-1 hardened evaluation CLI for nemotron_policy_workflow_v1 (Watchpoint B compliant, stdlib-only).

Features:
- OpenAI-compatible HTTP client with per-request exponential-backoff retries on
  HTTP 429/502/503/504 and transient socket/timeout errors.
- Default `--max-tokens 4096` for `nemotron_v3` reasoning traces + explicit
  per-band `finish_reason == "length"` truncation rate tracking.
- Local-dir AND HF `--data-url` loading with strict `--data-sha256` manifest
  enforcement (accepting dataset_sha256, files[items_filename], or probe_sha256).
- Concurrent ThreadPoolExecutor(16) with deterministic (item_id, seed) sorting.
- Reports per-suite, per-band (B1/B2/B3), and per-BFCL-subsplit (live_multiple,
  live_parallel_multiple, live_irrelevance) pass rates, reason_code histograms,
  single-arm 95% bootstrap CIs, and paired item-bootstrap 95% CIs against
  `--baseline-verdicts`.
- Exits 1 on SHA mismatch; exits 2 on zero scored items.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from verifier_dispatch import verify_completion

RETRYABLE_STATUS = frozenset({429, 502, 503, 504})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fetch_bytes(source: str, timeout: float = 60.0) -> bytes:
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "halo-ft-nemotron-eval/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    return Path(source).read_bytes()


def load_items_with_sha_guard(
    data_dir: str,
    items_filename: str,
    expected_sha: str | None,
    suites_filter: set[str] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    is_url = data_dir.startswith(("http://", "https://"))
    base = data_dir.rstrip("/")

    manifest_src = f"{base}/MANIFEST.json" if is_url else str(Path(data_dir) / "MANIFEST.json")
    items_src = f"{base}/{items_filename}" if is_url else str(Path(data_dir) / items_filename)

    manifest_bytes = _fetch_bytes(manifest_src)
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    items_bytes = _fetch_bytes(items_src)
    actual_sha = _sha256_bytes(items_bytes)

    file_pin = manifest.get("files", {}).get(items_filename)
    if file_pin and file_pin != actual_sha:
        print(
            f"ERROR: {items_filename} sha256 {actual_sha} != MANIFEST files[{items_filename!r}] {file_pin}",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if expected_sha:
        accepted = {
            h
            for h in (
                manifest.get("dataset_sha256"),
                manifest.get("probe_sha256"),
                file_pin,
            )
            if h
        }
        if expected_sha not in accepted and expected_sha != actual_sha:
            print(
                f"ERROR: --data-sha256 {expected_sha} mismatch; actual={actual_sha}, accepted={sorted(accepted)}",
                file=sys.stderr,
            )
            raise SystemExit(1)

    items = [json.loads(ln) for ln in items_bytes.decode("utf-8").splitlines() if ln.strip()]
    if suites_filter:
        filtered: list[dict[str, Any]] = []
        for it in items:
            suite_val = it.get("suite") or manifest.get("suite") or it.get("band") or ""
            if suite_val in suites_filter or it.get("band") in suites_filter or it.get("subsplit") in suites_filter:
                filtered.append(it)
        items = filtered
    return items, manifest


def _extract_reasoning_from_message(msg: dict[str, Any]) -> tuple[str, str]:
    """Return (raw_reasoning_text, reasoning_source), rejecting summary/encrypted-only blocks."""
    details = msg.get("reasoning_details")
    detail_types = (
        {d.get("type") for d in details if isinstance(d, dict) and d.get("type")}
        if isinstance(details, list)
        else set()
    )
    summary_or_enc_only = bool(detail_types) and detail_types.issubset({"reasoning.summary", "reasoning.encrypted"})

    raw_r = msg.get("reasoning")
    if isinstance(raw_r, str) and raw_r.strip():
        if summary_or_enc_only:
            return "", "summary_or_encrypted_only"
        return raw_r.strip(), "reasoning"

    raw_rc = msg.get("reasoning_content")
    if isinstance(raw_rc, str) and raw_rc.strip():
        if summary_or_enc_only:
            return "", "summary_or_encrypted_only"
        return raw_rc.strip(), "reasoning_content"

    if isinstance(details, list):
        texts = [
            d["text"].strip()
            for d in details
            if isinstance(d, dict) and d.get("type") == "reasoning.text" and isinstance(d.get("text"), str) and d["text"].strip()
        ]
        if texts:
            return "\n".join(texts), "reasoning_details_text"
        if summary_or_enc_only:
            return "", "summary_or_encrypted_only"

    return "", "empty"


def call_chat_completion(
    base_url: str,
    model: str,
    prompt: str,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    max_tokens: int,
    seed: int,
    max_retries: int,
    timeout: float,
    api_key: str | None = None,
    disable_thinking: bool = False,
    system_prompt: str | None = None,
    extra_body: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if top_k > 0:
        payload["top_k"] = top_k
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    if extra_body:
        payload.update(extra_body)
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": "halo-ft-nemotron/1.0"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    last_err = ""
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                choice = data["choices"][0]
                msg = choice.get("message", {})
                rc, rc_source = _extract_reasoning_from_message(msg)
                return {
                    "ok": True,
                    "content": msg.get("content") or "",
                    "reasoning_content": rc,
                    "reasoning_source": rc_source,
                    "finish_reason": choice.get("finish_reason") or "",
                    "usage": data.get("usage") or {},
                    "provider": data.get("provider") or "",
                    "response_model": data.get("model") or model,
                    "attempts": attempt + 1,
                }
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300].strip()
            except Exception:
                pass
            last_err = f"HTTP {e.code}: {e.reason}" + (f" ({err_body})" if err_body else "")
            if e.code not in RETRYABLE_STATUS or attempt == max_retries:
                break
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt == max_retries:
                break
        time.sleep(min(8.0, 0.5 * (2**attempt)))

    return {
        "ok": False,
        "content": "",
        "reasoning_content": "",
        "reasoning_source": "http_error",
        "finish_reason": "http_error",
        "usage": {},
        "provider": "",
        "response_model": model,
        "error": last_err,
        "attempts": max_retries + 1,
    }


def _bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 20261205) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return (round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4))


def _summarize_group(verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    by_item: dict[str, list[float]] = defaultdict(list)
    reasons = Counter()
    truncated = 0
    http_errors = 0
    non_trunc_samples = 0
    non_trunc_passes = 0
    for v in verdicts:
        by_item[v["item_id"]].append(float(v["reward"]))
        reasons[v["reason_code"]] += 1
        is_trunc = v.get("finish_reason") == "length"
        if is_trunc:
            truncated += 1
        else:
            non_trunc_samples += 1
            if v.get("passed") or float(v["reward"]) >= 1.0:
                non_trunc_passes += 1
        if v.get("finish_reason") == "http_error":
            http_errors += 1
    item_means = [sum(scores) / len(scores) for _, scores in sorted(by_item.items())]
    mean = round(sum(item_means) / len(item_means), 4) if item_means else 0.0
    ci_lo, ci_hi = _bootstrap_ci(item_means)
    tots = [
        int((v.get("usage") or {}).get("total_tokens") or (int((v.get("usage") or {}).get("prompt_tokens") or 0) + int((v.get("usage") or {}).get("completion_tokens") or 0)))
        for v in verdicts if v.get("usage")
    ]
    tots = [t for t in tots if t > 0]
    ptoks = sorted(int((v.get("usage") or {}).get("prompt_tokens") or 0) for v in verdicts if int((v.get("usage") or {}).get("prompt_tokens") or 0) > 0)
    ctoks = sorted(int((v.get("usage") or {}).get("completion_tokens") or 0) for v in verdicts if int((v.get("usage") or {}).get("completion_tokens") or 0) > 0)
    return {
        "median_prompt_tokens": ptoks[len(ptoks) // 2] if ptoks else None,
        "median_completion_tokens": ctoks[len(ctoks) // 2] if ctoks else None,
        "total_tokens_le_8192_rate": round(sum(1 for t in tots if t <= 8192) / len(tots), 4) if tots else None,
        "max_total_tokens": max(tots) if tots else None,
        "items": len(item_means),
        "samples": len(verdicts),
        "pass_rate": mean,
        "ci95": [ci_lo, ci_hi],
        "truncated_samples": truncated,
        "truncation_rate": round(truncated / max(1, len(verdicts)), 4),
        "non_truncated_samples": non_trunc_samples,
        "non_truncated_pass_rate": round(non_trunc_passes / non_trunc_samples, 4) if non_trunc_samples else 0.0,
        "http_errors": http_errors,
        "reason_counts": dict(reasons.most_common()),
    }


def _paired_bootstrap(cur_verdicts: list[dict[str, Any]], base_verdicts: list[dict[str, Any]]) -> dict[str, Any]:
    cur_by_item: dict[str, list[float]] = defaultdict(list)
    base_by_item: dict[str, list[float]] = defaultdict(list)
    for v in cur_verdicts:
        cur_by_item[v["item_id"]].append(float(v["reward"]))
    for v in base_verdicts:
        base_by_item[v["item_id"]].append(float(v["reward"]))
    common = sorted(set(cur_by_item.keys()) & set(base_by_item.keys()))
    deltas = [
        (sum(cur_by_item[i]) / len(cur_by_item[i])) - (sum(base_by_item[i]) / len(base_by_item[i]))
        for i in common
    ]
    mean_delta = round(sum(deltas) / len(deltas), 4) if deltas else 0.0
    lo, hi = _bootstrap_ci(deltas)
    return {"paired_items": len(common), "delta_pass_rate": mean_delta, "delta_ci95": [lo, hi]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a vLLM-served Nemotron model on nemotron_policy_workflow_v1.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data-dir", required=True, help="Local dataset dir or HF resolve/main URL")
    ap.add_argument("--items-filename", default="items.jsonl")
    ap.add_argument("--data-sha256", default=None)
    ap.add_argument("--suites", default=None, help="Optional comma-separated suite/band/subsplit filter")
    ap.add_argument("--seeds", default="42,137,2026")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--disable-thinking", action="store_true")
    ap.add_argument("--baseline-verdicts", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    suites_filter = {s.strip() for s in args.suites.split(",") if s.strip()} if args.suites else None
    items, manifest = load_items_with_sha_guard(args.data_dir, args.items_filename, args.data_sha256, suites_filter)
    if not items:
        print(f"NO ITEMS SCORED (data_dir={args.data_dir}, suites={suites_filter})", file=sys.stderr)
        return 2

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    top_p = 1.0 if args.temperature == 0.0 else args.top_p
    top_k = -1 if args.temperature == 0.0 else args.top_k

    tasks = [(it, sd) for it in items for sd in seeds]
    verdicts: list[dict[str, Any]] = []

    def _run_one(pair: tuple[dict[str, Any], int]) -> dict[str, Any]:
        it, sd = pair
        resp = call_chat_completion(
            args.base_url,
            args.model,
            it["prompt"],
            temperature=args.temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=args.max_tokens,
            seed=sd,
            max_retries=args.max_retries,
            timeout=args.timeout,
            disable_thinking=args.disable_thinking,
        )
        if not resp["ok"]:
            passed, reward, reason = False, 0.0, f"http_error:{resp.get('error', 'unknown')}"
        else:
            v = verify_completion(it, resp["content"])
            passed, reward, reason = v.passed, v.reward, v.reason_code
        return {
            "item_id": it["item_id"],
            "seed": sd,
            "suite": it.get("suite") or manifest.get("suite", ""),
            "band": it.get("band", ""),
            "subsplit": it.get("subsplit", ""),
            "domain": it.get("domain", ""),
            "passed": passed,
            "reward": reward,
            "reason_code": reason,
            "finish_reason": resp["finish_reason"],
            "attempts": resp["attempts"],
            "usage": resp["usage"],
            "reasoning_content": resp["reasoning_content"],
            "content": resp["content"],
        }

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for f in as_completed(futs):
            verdicts.append(f.result())

    verdicts.sort(key=lambda r: (r["item_id"], r["seed"]))

    summary: dict[str, Any] = {
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "disable_thinking": bool(args.disable_thinking),
        "seeds": seeds,
        "overall": _summarize_group(verdicts),
        "by_suite": {},
        "by_band": {},
        "by_subsplit": {},
        "by_domain": {},
    }

    for key_field, out_key in (("suite", "by_suite"), ("band", "by_band"), ("subsplit", "by_subsplit"), ("domain", "by_domain")):
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in verdicts:
            val = v.get(key_field)
            if val:
                groups[val].append(v)
        for gname, gvals in sorted(groups.items()):
            summary[out_key][gname] = _summarize_group(gvals)

    if args.baseline_verdicts and args.baseline_verdicts.exists():
        base_rows = [json.loads(ln) for ln in args.baseline_verdicts.read_text(encoding="utf-8").splitlines() if ln.strip()]
        summary["paired_vs_baseline"] = _paired_bootstrap(verdicts, base_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    verdicts_raw = "".join(json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n" for v in verdicts).encode("utf-8")
    (args.out_dir / "verdicts.jsonl").write_bytes(verdicts_raw)
    summary_raw = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (args.out_dir / "summary.json").write_bytes(summary_raw)
    print(summary_raw.decode("utf-8"), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
