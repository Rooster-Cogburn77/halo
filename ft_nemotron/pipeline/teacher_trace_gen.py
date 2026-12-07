"""Execution-verified teacher reasoning trace generator (OpenRouter / HF Jobs -> sft_train_v5.jsonl).

Guardrails enforced by construction:
1. Permissive open-weights allowlist + raw CoT verification:
   - Only Apache-2.0 / MIT open-weights reasoners are allowed by default (never closed APIs with
     distillation ToS bans).
   - Verifies raw, unredacted reasoning text (rejects empty / summary-only / encrypted-only / <40 char
     trivial reasoning) and checks raw_cot_rate >= 0.90 on the 18-item pre-gate.
2. Teacher-only system prompt + Pass-2 STaR anti-leak filter:
   - Teacher-only system prompt enforces a concise (<= 450 words) full-contract audit of every method
     beyond the smoke test, while sft_train_v5.jsonl stores ONLY the exact 2-turn student prompt.
   - Pass-2 STaR runs ONLY on Pass-1 misses using a sanitized behavior-only hint (never showing hidden
     test names) and hard-rejects any Pass-2 trace mentioning hidden tests, retry/previous attempt,
     test_01..test_15, Hidden* classes, or failed/failing test.
3. Separate Pass-1 vs Pass-2 accounting + mandatory Pass-1 floor gate:
   - Logs pass1_clean_items vs pass2_star_clean_items separately in pregate_summary.json / MANIFEST_V5.json.
   - Requires Pass-1 alone to clear >= 0.40 overall and >= 0.20 per band before expanding to 630 items.
   - SFT winner selection strictly prefers clean Pass-1 winners over Pass-2 STaR winners, with strict
     reward == 1.0 canonicalized `# FILE:` verification and synthetic_backfill_count == 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from code_patch_verifier import (
    extract_patch_envelope,
    find_banned_prompt_substrings,
    format_patch_blocks,
    verify_completion,
)
from eval_model_cli import call_chat_completion
from verifier_dispatch import tie_break_primary_metric

TEACHER_SYSTEM_PROMPT = (
    "You are auditing a small Python repository against its read-only contract specification.\n"
    "In your reasoning:\n"
    "1. Read every contract clause and configuration constant in the read-only spec file(s), then audit "
    "EVERY method in EVERY editable file line by line — never stop after fixing the smoke-test traceback alone.\n"
    "2. Identify all concrete contract defects (both smoke-test bugs and any hidden contract bugs in other "
    "methods) and their exact fixes in one concise pass (target <= 450 words; do not repeat yourself, loop, "
    "or draft full file contents inside your reasoning).\n"
    "3. In your final response, output ONLY complete ```python code block(s) with `# FILE: <path>` on line 1 "
    "for the editable file(s), with zero surrounding prose."
)

# Guardrail 1: Permissively licensed open-weights reasoners only (Apache-2.0 / MIT).
PERMISSIVE_TEACHER_MODELS: dict[str, str] = {
    "openai/gpt-oss-120b": "Apache-2.0",
    "openai/gpt-oss-20b": "Apache-2.0",
    "deepseek/deepseek-r1-0528": "MIT",
    "deepseek/deepseek-r1": "MIT",
    "qwen/qwen3-235b-a22b-thinking-2507": "Apache-2.0",
    "qwen/qwen3-30b-a3b-thinking-2507": "Apache-2.0",
    "qwen/qwen3-32b": "Apache-2.0",
    "Qwen/Qwen3-32B": "Apache-2.0",
    "qwen3-32b": "Apache-2.0",
    "gpt-oss-120b": "Apache-2.0",
}

MIN_RAW_COT_CHARS = 40

# Guardrail 2: Hidden-test artifact patterns (rejected on ALL passes)
_HIDDEN_TEST_LEAK_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hidden_test_phrase", re.compile(r"\bhidden\s+tests?\b", re.IGNORECASE)),
    ("hidden_test_class", re.compile(r"\bHidden[A-Za-z0-9_]*Tests?\b")),
    ("numbered_test_name", re.compile(r"\btest_\d+(?:_[a-z0-9_]+)?\b", re.IGNORECASE)),
    ("cpv_runner_token", re.compile(r"_cpv_", re.IGNORECASE)),
)

# Guardrail 2: Hindsight / retry artifact patterns (rejected on Pass-2 STaR traces)
_PASS2_HINDSIGHT_LEAK_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "retry_word",
        re.compile(
            r"\bretr(?:y(?!(?:[-_\s]+after|\s+(?:time|delay|seconds?|sec|wait|duration|cooldown|value|field|param|arg))\b)|ying|ied|ies)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "previous_attempt",
        re.compile(r"\b(?:previous|prior|earlier|first|last|second)\s+(?:attempt|try|patch|audit|pass|version)\b", re.IGNORECASE),
    ),
    ("failed_test", re.compile(r"\bfailed\s+tests?\b", re.IGNORECASE)),
    ("failing_test", re.compile(r"\bfailing\s+tests?\b", re.IGNORECASE)),
    ("hidden_suite", re.compile(r"\bhidden\s+(?:suite|checks?|cases?|spec)\b", re.IGNORECASE)),
    ("missed_earlier", re.compile(r"\bmissed\s+(?:earlier|before|previously)\b", re.IGNORECASE)),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _percentile(sorted_vals: list[int], pct: float) -> int | None:
    if not sorted_vals:
        return None
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return int(sorted_vals[idx])


def _bug_slugs(variant_sig: str) -> list[str]:
    if not variant_sig:
        return []
    return [s for s in variant_sig.split(":")[-1].split("+") if s]


def compute_strict_slugs(items: list[dict[str, Any]]) -> list[str]:
    all_slugs = {sl for it in items for sl in _bug_slugs(str(it.get("variant_sig") or ""))}
    if not all_slugs:
        return []
    src_corpus = "\n".join(str(v) for it in items for v in (it.get("repo_files") or {}).values())
    return sorted(s for s in all_slugs if s not in src_corpus)


def validate_teacher_model(model: str, *, allow_unlisted: bool = False) -> str:
    """Return permissive license string or raise ValueError for unlisted/closed models."""
    if model in PERMISSIVE_TEACHER_MODELS:
        return PERMISSIVE_TEACHER_MODELS[model]
    low = model.lower()
    for k, lic in PERMISSIVE_TEACHER_MODELS.items():
        if k.lower() == low:
            return lic
    if allow_unlisted:
        return "UNLISTED_OVERRIDE"
    raise ValueError(
        f"Teacher model {model!r} is not in PERMISSIVE_TEACHER_MODELS "
        f"({sorted(PERMISSIVE_TEACHER_MODELS)}). Closed APIs with distillation bans are blocked."
    )


def find_hidden_test_leaks(text: str) -> list[str]:
    return [name for name, rx in _HIDDEN_TEST_LEAK_RES if rx.search(text)]


def find_pass2_leaks(text: str) -> list[str]:
    hits = find_hidden_test_leaks(text)
    hits.extend(name for name, rx in _PASS2_HINDSIGHT_LEAK_RES if rx.search(text))
    return hits


def sanitize_failure_hint(rec: dict[str, Any]) -> str:
    """Build a spec-level Pass-2 STaR audit focus hint with ZERO hidden test names or retry phrasing."""
    reason = str(rec.get("reason_code") or "")
    details = rec.get("details") or {}
    if reason == "exec:test_failed":
        first = str(details.get("first_failure") or "").strip()
        tok = first.split()[0] if first else ""
        behavior = re.sub(r"^test_\d+_", "", tok, flags=re.IGNORECASE)
        behavior = re.sub(r"^test_", "", behavior, flags=re.IGNORECASE).replace("_", " ").strip()
        if behavior and not re.search(r"hidden|cpv", behavior, re.IGNORECASE):
            return (
                f"Additional audit focus: double-check the contract semantics around '{behavior}', "
                "plus every other clause and edge case across all methods. "
                "Write your reasoning strictly as a clean standalone first-pass code audit."
            )
    if reason.startswith(("ast:", "scope:", "extract:", "schema:")):
        return (
            "Additional audit focus: ensure output contains ONLY valid ```python blocks with `# FILE: <path>` "
            "for editable files only, valid Python syntax, and no disallowed imports/calls. "
            "Write your reasoning strictly as a clean standalone first-pass code audit."
        )
    return (
        "Additional audit focus: carefully re-verify every boundary condition, exception type, flag, "
        "and state transition against every line of the read-only spec. "
        "Write your reasoning strictly as a clean standalone first-pass code audit."
    )


def build_pass2_system_prompt(base_system_prompt: str | None, best_fail_rec: dict[str, Any]) -> str:
    base = (base_system_prompt or TEACHER_SYSTEM_PROMPT).strip()
    return base + "\n\n" + sanitize_failure_hint(best_fail_rec)


def estimate_reasoning_tokens(resp: dict[str, Any], rc: str, content: str) -> int:
    usage = resp.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    rt = details.get("reasoning_tokens")
    if isinstance(rt, (int, float)) and rt > 0:
        return int(rt)
    ct = usage.get("completion_tokens")
    if isinstance(ct, (int, float)) and ct > 0:
        total_chars = len(rc) + len(content)
        if total_chars > 0:
            return max(1, int(round(float(ct) * (len(rc) / total_chars))))
    return max(1, int(round(len(rc) / 3.5))) if rc else 0


def band_limits(
    band: str,
    *,
    b12_max_tokens: int,
    b3_max_tokens: int,
    b12_max_reasoning_tokens: int,
    b3_max_reasoning_tokens: int,
) -> tuple[int, int]:
    if band == "B3":
        return b3_max_tokens, b3_max_reasoning_tokens
    return b12_max_tokens, b12_max_reasoning_tokens


def select_pregate_items(items: list[dict[str, Any]], per_cell: int = 1) -> list[dict[str, Any]]:
    """Deterministically pick `per_cell` items per (band, domain) cell (18 items for 3 bands x 6 families)."""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for it in sorted(items, key=lambda x: (x.get("band", ""), x.get("domain", ""), x["item_id"])):
        buckets[(it.get("band", ""), it.get("domain", ""))].append(it)
    selected: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        selected.extend(buckets[key][: max(1, per_cell)])
    return selected


def evaluate_rollout_record(
    item: dict[str, Any],
    rec: dict[str, Any],
    *,
    b12_max_reasoning_tokens: int,
    b3_max_reasoning_tokens: int,
    strict_slugs: list[str] | None = None,
) -> tuple[bool, str, str]:
    """Return (is_clean_sft_candidate, filter_reason, canonical_content)."""
    if not rec.get("ok"):
        return False, "http_error", ""
    if rec.get("finish_reason") != "stop":
        return False, f"finish:{rec.get('finish_reason') or 'unknown'}", ""
    rc_source = str(rec.get("reasoning_source") or "")
    if rc_source == "summary_or_encrypted_only":
        return False, "redacted_or_summary_reasoning", ""
    rc = (rec.get("reasoning_content") or "").strip()
    if not rc:
        return False, "empty_reasoning", ""
    if len(rc) < MIN_RAW_COT_CHARS:
        return False, "trivial_reasoning", ""
    if find_banned_prompt_substrings(rc):
        return False, "banned_tag_in_reasoning", ""
    if strict_slugs and any(sl in rc for sl in strict_slugs):
        return False, "slug_leak_in_reasoning", ""
    pass_num = int(rec.get("pass_num") or 1)
    if pass_num >= 2:
        p2_leaks = find_pass2_leaks(rc)
        if p2_leaks:
            return False, f"pass2_leak:{p2_leaks[0]}", ""
    else:
        ht_leaks = find_hidden_test_leaks(rc)
        if ht_leaks:
            return False, f"hidden_test_leak:{ht_leaks[0]}", ""
    if not rec.get("passed") or float(rec.get("reward") or 0.0) < 1.0:
        return False, str(rec.get("reason_code") or "exec_failed"), ""
    _, max_rc = band_limits(
        str(item.get("band") or ""),
        b12_max_tokens=4096,
        b3_max_tokens=5120,
        b12_max_reasoning_tokens=b12_max_reasoning_tokens,
        b3_max_reasoning_tokens=b3_max_reasoning_tokens,
    )
    est_rt = int(rec.get("est_reasoning_tokens") or 0)
    if est_rt <= 0:
        est_rt = max(1, int(round(len(rc) / 3.5)))
    if est_rt > max_rc:
        return False, f"reasoning_over_cap:{est_rt}>{max_rc}", ""
    canonical = (rec.get("canonical_content") or "").strip()
    if not canonical:
        return False, "empty_canonical_content", ""
    if find_banned_prompt_substrings(canonical):
        return False, "banned_tag_in_content", ""
    return True, "ok", canonical


def summarize_rollouts(
    items: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
    *,
    b12_max_reasoning_tokens: int,
    b3_max_reasoning_tokens: int,
    strict_slugs: list[str] | None = None,
) -> dict[str, Any]:
    item_map = {it["item_id"]: it for it in items}
    by_item: dict[str, list[dict[str, Any]]] = {it["item_id"]: [] for it in items}
    for r in rollouts:
        if r["item_id"] in by_item:
            by_item[r["item_id"]].append(r)

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n_items = len(subset)
        n_samples = 0
        pass1_samples = 0
        pass2_samples = 0
        trunc_samples = 0
        http_errs = 0
        raw_pass_items = 0
        clean_pass_items = 0
        pass1_clean_items = 0
        pass2_star_clean_items = 0
        pass2_leak_rejected = 0
        over_cap_pass_samples = 0
        non_trunc_ok_samples = 0
        raw_cot_samples = 0
        total_cost_usd = 0.0
        all_rc_toks: list[int] = []
        pass_rc_toks: list[int] = []
        reason_hist: Counter[str] = Counter()
        rc_source_hist: Counter[str] = Counter()

        for it in subset:
            recs = by_item[it["item_id"]]
            has_raw = False
            has_p1_clean = False
            has_p2_clean = False
            for r in recs:
                n_samples += 1
                pnum = int(r.get("pass_num") or 1)
                if pnum >= 2:
                    pass2_samples += 1
                else:
                    pass1_samples += 1
                usage = r.get("usage") or {}
                cost = usage.get("cost")
                if isinstance(cost, (int, float)):
                    total_cost_usd += float(cost)
                if r.get("finish_reason") == "length":
                    trunc_samples += 1
                if not r.get("ok"):
                    http_errs += 1
                else:
                    src = str(r.get("reasoning_source") or ("reasoning_content" if r.get("reasoning_content") else "empty"))
                    rc_source_hist[src] += 1
                    if r.get("finish_reason") != "length":
                        non_trunc_ok_samples += 1
                        rc_txt = (r.get("reasoning_content") or "").strip()
                        if src != "summary_or_encrypted_only" and len(rc_txt) >= MIN_RAW_COT_CHARS:
                            raw_cot_samples += 1
                rt = int(r.get("est_reasoning_tokens") or 0)
                if rt > 0:
                    all_rc_toks.append(rt)
                if r.get("passed") and float(r.get("reward") or 0.0) >= 1.0:
                    has_raw = True
                    if rt > 0:
                        pass_rc_toks.append(rt)
                ok_clean, freason, _ = evaluate_rollout_record(
                    it,
                    r,
                    b12_max_reasoning_tokens=b12_max_reasoning_tokens,
                    b3_max_reasoning_tokens=b3_max_reasoning_tokens,
                    strict_slugs=strict_slugs,
                )
                reason_hist[freason] += 1
                if freason.startswith("reasoning_over_cap:"):
                    over_cap_pass_samples += 1
                if freason.startswith(("pass2_leak:", "hidden_test_leak:")):
                    pass2_leak_rejected += 1
                if ok_clean:
                    if pnum >= 2:
                        has_p2_clean = True
                    else:
                        has_p1_clean = True
            if has_raw:
                raw_pass_items += 1
            if has_p1_clean:
                pass1_clean_items += 1
                clean_pass_items += 1
            elif has_p2_clean:
                pass2_star_clean_items += 1
                clean_pass_items += 1

        all_rc_toks.sort()
        pass_rc_toks.sort()
        return {
            "items": n_items,
            "samples": n_samples,
            "pass1_samples": pass1_samples,
            "pass2_samples": pass2_samples,
            "raw_pass_items": raw_pass_items,
            "raw_pass_at_k": round(raw_pass_items / max(1, n_items), 4),
            "pass1_clean_items": pass1_clean_items,
            "pass1_clean_pass_at_k": round(pass1_clean_items / max(1, n_items), 4),
            "pass2_star_clean_items": pass2_star_clean_items,
            "clean_pass_items": clean_pass_items,
            "clean_pass_at_k": round(clean_pass_items / max(1, n_items), 4),
            "truncated_samples": trunc_samples,
            "truncation_rate": round(trunc_samples / max(1, n_samples), 4),
            "raw_cot_samples": raw_cot_samples,
            "non_trunc_ok_samples": non_trunc_ok_samples,
            "raw_cot_rate": round(raw_cot_samples / max(1, non_trunc_ok_samples), 4),
            "reasoning_sources": dict(rc_source_hist.most_common()),
            "pass2_leak_rejected_samples": pass2_leak_rejected,
            "http_errors": http_errs,
            "over_cap_pass_samples": over_cap_pass_samples,
            "total_cost_usd": round(total_cost_usd, 6),
            "reasoning_tokens_all": {
                "p50": _percentile(all_rc_toks, 50),
                "p90": _percentile(all_rc_toks, 90),
                "max": all_rc_toks[-1] if all_rc_toks else None,
            },
            "reasoning_tokens_pass": {
                "p50": _percentile(pass_rc_toks, 50),
                "p90": _percentile(pass_rc_toks, 90),
                "max": pass_rc_toks[-1] if pass_rc_toks else None,
            },
            "filter_reason_counts": dict(reason_hist.most_common()),
        }

    by_band: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_band[str(it.get("band") or "UNKNOWN")].append(it)
        by_domain[str(it.get("domain") or "UNKNOWN")].append(it)

    return {
        "overall": _agg(items),
        "by_band": {b: _agg(lst) for b, lst in sorted(by_band.items())},
        "by_domain": {d: _agg(lst) for d, lst in sorted(by_domain.items())},
        "missed_item_ids": sorted(
            iid
            for iid, recs in by_item.items()
            if not any(
                evaluate_rollout_record(
                    item_map[iid],
                    r,
                    b12_max_reasoning_tokens=b12_max_reasoning_tokens,
                    b3_max_reasoning_tokens=b3_max_reasoning_tokens,
                    strict_slugs=strict_slugs,
                )[0]
                for r in recs
            )
        ),
    }


def check_pregate(
    summary: dict[str, Any],
    *,
    min_overall: float,
    min_band: float,
    min_pass1_overall: float,
    min_pass1_band: float,
    max_trunc: float,
    min_raw_cot: float = 0.90,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    ov = summary["overall"]
    if ov["non_trunc_ok_samples"] == 0 or ov["raw_cot_rate"] < min_raw_cot:
        reasons.append(f"raw_cot_rate={ov['raw_cot_rate']:.4f} < {min_raw_cot:.4f}")
    if ov["pass1_clean_pass_at_k"] < min_pass1_overall:
        reasons.append(f"overall_pass1_clean_pass_at_k={ov['pass1_clean_pass_at_k']:.4f} < {min_pass1_overall:.4f}")
    if ov["clean_pass_at_k"] < min_overall:
        reasons.append(f"overall_clean_pass_at_k={ov['clean_pass_at_k']:.4f} < {min_overall:.4f}")
    if ov["truncation_rate"] > max_trunc:
        reasons.append(f"overall_truncation_rate={ov['truncation_rate']:.4f} > {max_trunc:.4f}")
    for band, bstats in sorted(summary["by_band"].items()):
        if bstats["pass1_clean_pass_at_k"] < min_pass1_band:
            reasons.append(f"{band}_pass1_clean_pass_at_k={bstats['pass1_clean_pass_at_k']:.4f} < {min_pass1_band:.4f}")
        if bstats["clean_pass_at_k"] < min_band:
            reasons.append(f"{band}_clean_pass_at_k={bstats['clean_pass_at_k']:.4f} < {min_band:.4f}")
    return (len(reasons) == 0), reasons


def build_sft_v5_from_rollouts(
    items: list[dict[str, Any]],
    rollouts: list[dict[str, Any]],
    out_dir: Path,
    *,
    teacher_model: str,
    provider: str,
    teacher_license: str,
    items_sha256: str,
    b12_max_reasoning_tokens: int,
    b3_max_reasoning_tokens: int,
    max_winners_per_task: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    strict_slugs = compute_strict_slugs(items)
    summary = summarize_rollouts(
        items,
        rollouts,
        b12_max_reasoning_tokens=b12_max_reasoning_tokens,
        b3_max_reasoning_tokens=b3_max_reasoning_tokens,
        strict_slugs=strict_slugs,
    )

    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rollouts:
        by_item[r["item_id"]].append(r)

    sft_lines: list[str] = []
    band_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    selected_rc_toks: list[int] = []
    selected_rc_by_band: dict[str, list[int]] = defaultdict(list)
    selected_items = 0
    pass1_selected_rows = 0
    pass2_star_selected_rows = 0

    for it in sorted(items, key=lambda x: x["item_id"]):
        iid = it["item_id"]
        candidates: list[tuple[tuple[int, int, int, int, int], dict[str, Any], str]] = []
        for r in by_item.get(iid, []):
            ok_clean, _, canonical = evaluate_rollout_record(
                it,
                r,
                b12_max_reasoning_tokens=b12_max_reasoning_tokens,
                b3_max_reasoning_tokens=b3_max_reasoning_tokens,
                strict_slugs=strict_slugs,
            )
            if not ok_clean:
                continue
            rc = r["reasoning_content"].strip()
            est_rt = int(r.get("est_reasoning_tokens") or max(1, int(round(len(rc) / 3.5))))
            chg = int(r.get("changed_lines") or tie_break_primary_metric(it, canonical))
            pnum = int(r.get("pass_num") or 1)
            # Pass-1 ALWAYS beats Pass-2 STaR; within same pass prefer shortest reasoning & smallest edit.
            key = (pnum, est_rt, chg, len(rc), int(r["seed"]))
            candidates.append((key, r, canonical))
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[0])
        chosen = candidates[: max(1, max_winners_per_task)]
        selected_items += 1
        for _, r, canonical in chosen:
            rc = r["reasoning_content"].strip()
            est_rt = int(r.get("est_reasoning_tokens") or max(1, int(round(len(rc) / 3.5))))
            band = str(it.get("band") or "")
            domain = str(it.get("domain") or "")
            pnum = int(r.get("pass_num") or 1)
            if pnum >= 2:
                pass2_star_selected_rows += 1
            else:
                pass1_selected_rows += 1
            band_counts[band] += 1
            domain_counts[domain] += 1
            selected_rc_toks.append(est_rt)
            selected_rc_by_band[band].append(est_rt)
            row = {
                "item_id": iid,
                "band": band,
                "domain": domain,
                "teacher_model": teacher_model,
                "teacher_provider": provider,
                "teacher_pass": pnum,
                "teacher_seed": int(r["seed"]),
                "est_reasoning_tokens": est_rt,
                "completion_tokens": int((r.get("usage") or {}).get("completion_tokens") or 0),
                "changed_lines": int(r.get("changed_lines") or tie_break_primary_metric(it, canonical)),
                # Exact 2-turn student prompt (zero teacher system prompt stored in training rows!)
                "messages": [
                    {"role": "user", "content": it["prompt"]},
                    {"role": "assistant", "reasoning_content": rc, "content": canonical},
                ],
            }
            sft_lines.append(json.dumps(row, ensure_ascii=False) + "\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    sft_bytes = "".join(sft_lines).encode("utf-8")
    (out_dir / "sft_train_v5.jsonl").write_bytes(sft_bytes)

    rollouts_path = out_dir / "teacher_rollouts.jsonl"
    rollouts_sha = _sha256_file(rollouts_path) if rollouts_path.is_file() else ""

    selected_rc_toks.sort()
    rc_band_stats: dict[str, dict[str, int | None]] = {}
    for b, vals in sorted(selected_rc_by_band.items()):
        vals.sort()
        rc_band_stats[b] = {
            "min": vals[0],
            "p50": _percentile(vals, 50),
            "p90": _percentile(vals, 90),
            "max": vals[-1],
        }

    gen_prefix = "openrouter" if provider == "openrouter" else "HF Jobs"
    manifest = {
        "suite": "train_sft1_v5_teacher",
        "teacher_model": teacher_model,
        "teacher_provider": provider,
        "teacher_license": teacher_license,
        "generated_with_entry": f"{gen_prefix}: {teacher_model}",
        "items_input_count": len(items),
        "items_input_sha256": items_sha256,
        "items_with_clean_pass": selected_items,
        "pass1_clean_items": summary["overall"]["pass1_clean_items"],
        "pass2_star_clean_items": summary["overall"]["pass2_star_clean_items"],
        "pass1_selected_rows": pass1_selected_rows,
        "pass2_star_selected_rows": pass2_star_selected_rows,
        "sft_rows": len(sft_lines),
        "max_winners_per_task": max_winners_per_task,
        "synthetic_backfill_count": 0,
        "strict_reward_eq_1": True,
        "b12_max_reasoning_tokens": b12_max_reasoning_tokens,
        "b3_max_reasoning_tokens": b3_max_reasoning_tokens,
        "band_counts": dict(sorted(band_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "total_cost_usd": summary["overall"]["total_cost_usd"],
        "raw_cot_rate": summary["overall"]["raw_cot_rate"],
        "pass2_leak_rejected_samples": summary["overall"]["pass2_leak_rejected_samples"],
        "selected_reasoning_tokens": {
            "min": selected_rc_toks[0] if selected_rc_toks else None,
            "p50": _percentile(selected_rc_toks, 50),
            "p90": _percentile(selected_rc_toks, 90),
            "max": selected_rc_toks[-1] if selected_rc_toks else None,
            "by_band": rc_band_stats,
        },
        "strict_slugs_checked": len(strict_slugs),
        "slug_leaks": 0,
        "banned_tag_hits": 0,
        "sft_train_v5_jsonl_sha256": hashlib.sha256(sft_bytes).hexdigest(),
        "teacher_rollouts_jsonl_sha256": rollouts_sha,
    }
    (out_dir / "MANIFEST_V5.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    (out_dir / "teacher_summary.json").write_bytes(
        (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return manifest, summary


def _pick_best_failed_rollout(recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the highest partial-score failed Pass-1 attempt to extract a sanitized audit focus hint."""
    def _rank(r: dict[str, Any]) -> tuple[int, float, int]:
        is_test_fail = 1 if r.get("reason_code") == "exec:test_failed" else 0
        det = r.get("details") or {}
        tr = int(det.get("tests_run") or 0)
        fl = int(det.get("failures") or 0) + int(det.get("errors") or 0)
        frac = ((tr - fl) / tr) if tr > 0 else 0.0
        has_first = 1 if det.get("first_failure") else 0
        return (is_test_fail, frac, has_first)

    return max(recs, key=_rank) if recs else {}


def sample_items(
    items: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    rollouts_path: Path,
    existing_keys: set[tuple[str, int, int]],
    n_samples: int,
    base_seed: int,
    pass_num: int,
    temperature: float,
    top_p: float,
    top_k: int,
    b12_max_tokens: int,
    b3_max_tokens: int,
    max_workers: int,
    timeout: float,
    max_retries: int,
    api_key: str | None = None,
    system_prompt_by_item: dict[str, str | None] | None = None,
    default_system_prompt: str | None = None,
    extra_body: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    seeds = [base_seed + i for i in range(n_samples)]
    tasks = [(it, sd) for it in items for sd in seeds if (it["item_id"], pass_num, sd) not in existing_keys]
    if not tasks:
        return []

    rollouts_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    new_records: list[dict[str, Any]] = []
    t0 = time.monotonic()

    def _run_one(pair: tuple[dict[str, Any], int]) -> dict[str, Any]:
        it, sd = pair
        max_tok, _ = band_limits(
            str(it.get("band") or ""),
            b12_max_tokens=b12_max_tokens,
            b3_max_tokens=b3_max_tokens,
            b12_max_reasoning_tokens=2400,
            b3_max_reasoning_tokens=2800,
        )
        sys_prompt = (
            system_prompt_by_item.get(it["item_id"], default_system_prompt)
            if system_prompt_by_item is not None
            else default_system_prompt
        )
        resp = call_chat_completion(
            base_url,
            model,
            it["prompt"],
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            max_tokens=max_tok,
            seed=sd,
            max_retries=max_retries,
            timeout=timeout,
            api_key=api_key,
            system_prompt=sys_prompt,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        rc = (resp.get("reasoning_content") or "").strip()
        rc_source = str(resp.get("reasoning_source") or ("reasoning_content" if rc else "empty"))
        content = (resp.get("content") or "").strip()
        est_rt = estimate_reasoning_tokens(resp, rc, content)

        passed = False
        reward = 0.0
        reason_code = "http_error"
        details: dict[str, Any] = {}
        canonical_content = ""
        changed_lines: int | None = None

        if resp["ok"]:
            if resp.get("finish_reason") == "length":
                reason_code = "truncated"
            elif rc_source == "summary_or_encrypted_only":
                reason_code = "redacted_or_summary_reasoning"
            elif not rc:
                reason_code = "empty_reasoning"
            elif not content:
                reason_code = "empty_content"
            else:
                v = verify_completion(it, content)
                passed = bool(v.passed)
                reward = float(v.reward)
                reason_code = str(v.reason_code)
                details = dict(v.details or {})
                if passed and reward >= 1.0:
                    files, ext_reason = extract_patch_envelope(content, editable_files=it.get("editable_files"))
                    if files is None:
                        passed, reward, reason_code = False, 0.0, f"canonical_extract:{ext_reason}"
                    else:
                        canonical_content = format_patch_blocks(files)
                        if canonical_content != content:
                            v2 = verify_completion(it, canonical_content)
                            if not v2.passed or float(v2.reward) < 1.0:
                                passed, reward, reason_code = False, 0.0, f"canonical_reverify:{v2.reason_code}"
                                canonical_content = ""
                        if passed:
                            changed_lines = tie_break_primary_metric(it, canonical_content)
        else:
            reason_code = f"http_error:{resp.get('error', 'unknown')}"

        return {
            "item_id": it["item_id"],
            "band": it.get("band", ""),
            "domain": it.get("domain", ""),
            "pass_num": pass_num,
            "source": "pass2_star" if pass_num >= 2 else "pass1",
            "seed": sd,
            "max_tokens": max_tok,
            "ok": bool(resp["ok"]),
            "finish_reason": resp.get("finish_reason") or "",
            "attempts": int(resp.get("attempts") or 1),
            "provider": resp.get("provider") or "",
            "response_model": resp.get("response_model") or model,
            "reasoning_source": rc_source,
            "usage": resp.get("usage") or {},
            "est_reasoning_tokens": est_rt,
            "passed": passed,
            "reward": reward,
            "reason_code": reason_code,
            "details": details,
            "changed_lines": changed_lines,
            "reasoning_content": rc,
            "content": content,
            "canonical_content": canonical_content,
        }

    done = 0
    total = len(tasks)
    with rollouts_path.open("ab") as fh, ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            line = (json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            with write_lock:
                fh.write(line)
                fh.flush()
                new_records.append(rec)
                existing_keys.add((rec["item_id"], int(rec["pass_num"]), int(rec["seed"])))
                done += 1
                if done % 24 == 0 or done == total:
                    elapsed = max(0.001, time.monotonic() - t0)
                    print(
                        f"[teacher_trace_gen:pass{pass_num}] progress {done}/{total} ({done / elapsed:.2f} req/s, elapsed={elapsed:.1f}s)",
                        flush=True,
                    )
    return new_records


def run_pass2_star_on_misses(
    items: list[dict[str, Any]],
    *,
    rollouts_path: Path,
    existing_keys: set[tuple[str, int, int]],
    strict_slugs: list[str],
    base_url: str,
    model: str,
    n_samples_pass2: int,
    pass2_base_seed: int,
    temperature: float,
    top_p: float,
    top_k: int,
    b12_max_tokens: int,
    b3_max_tokens: int,
    b12_max_reasoning_tokens: int,
    b3_max_reasoning_tokens: int,
    max_workers: int,
    timeout: float,
    max_retries: int,
    api_key: str | None,
    base_system_prompt: str | None,
    extra_body: dict[str, Any] | None,
    extra_headers: dict[str, str] | None,
) -> list[dict[str, Any]]:
    if n_samples_pass2 <= 0:
        return []
    cur = _load_jsonl(rollouts_path)
    by_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in cur:
        by_item[r["item_id"]].append(r)

    missed_items: list[dict[str, Any]] = []
    p2_prompts: dict[str, str | None] = {}
    for it in items:
        iid = it["item_id"]
        recs = by_item.get(iid, [])
        has_clean = any(
            evaluate_rollout_record(
                it,
                r,
                b12_max_reasoning_tokens=b12_max_reasoning_tokens,
                b3_max_reasoning_tokens=b3_max_reasoning_tokens,
                strict_slugs=strict_slugs,
            )[0]
            for r in recs
            if int(r.get("pass_num") or 1) == 1
        )
        if not has_clean:
            missed_items.append(it)
            p1_recs = [r for r in recs if int(r.get("pass_num") or 1) == 1]
            best_fail = _pick_best_failed_rollout(p1_recs)
            p2_prompts[iid] = build_pass2_system_prompt(base_system_prompt, best_fail)

    if not missed_items:
        return []
    print(
        f"[teacher_trace_gen] running Pass-2 STaR on {len(missed_items)}/{len(items)} Pass-1 misses x {n_samples_pass2} rollouts...",
        flush=True,
    )
    return sample_items(
        missed_items,
        base_url=base_url,
        model=model,
        rollouts_path=rollouts_path,
        existing_keys=existing_keys,
        n_samples=n_samples_pass2,
        base_seed=pass2_base_seed,
        pass_num=2,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        b12_max_tokens=b12_max_tokens,
        b3_max_tokens=b3_max_tokens,
        max_workers=max_workers,
        timeout=timeout,
        max_retries=max_retries,
        api_key=api_key,
        system_prompt_by_item=p2_prompts,
        default_system_prompt=base_system_prompt,
        extra_body=extra_body,
        extra_headers=extra_headers,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate execution-verified teacher traces for sft_train_v5.jsonl.")
    ap.add_argument("--provider", choices=("vllm", "openrouter", "hf_jobs"), default="vllm")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="qwen3-32b")
    ap.add_argument("--teacher-label", default=None)
    ap.add_argument("--allow-unlisted-model", action="store_true")
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--teacher-system-prompt", choices=("default", "none"), default="default")
    ap.add_argument("--reasoning-effort", choices=("none", "minimal", "low", "medium", "high"), default="none")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--items-sha256", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("pregate", "full"), default="full")
    ap.add_argument("--pregate-first", action="store_true")
    ap.add_argument("--pregate-per-cell", type=int, default=1)
    ap.add_argument("--pregate-min-overall", type=float, default=0.50)
    ap.add_argument("--pregate-min-band", type=float, default=0.25)
    ap.add_argument("--pregate-min-pass1-overall", type=float, default=0.40)
    ap.add_argument("--pregate-min-pass1-band", type=float, default=0.20)
    ap.add_argument("--pregate-max-trunc", type=float, default=0.35)
    ap.add_argument("--pregate-min-raw-cot", type=float, default=0.90)
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--n-samples-pass2", type=int, default=0)
    ap.add_argument("--base-seed", type=int, default=4201)
    ap.add_argument("--pass2-base-seed", type=int, default=5201)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--b12-max-tokens", type=int, default=4096)
    ap.add_argument("--b3-max-tokens", type=int, default=5120)
    ap.add_argument("--b12-max-reasoning-tokens", type=int, default=2400)
    ap.add_argument("--b3-max-reasoning-tokens", type=int, default=2800)
    ap.add_argument("--max-winners-per-task", type=int, default=1)
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rebuild-only", action="store_true")
    args = ap.parse_args(argv)

    teacher_label = args.teacher_label or args.model
    try:
        teacher_license = validate_teacher_model(teacher_label, allow_unlisted=args.allow_unlisted_model)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 5

    actual_sha = _sha256_file(args.items)
    if args.items_sha256 and actual_sha != args.items_sha256:
        print(f"ERROR: items sha256 {actual_sha} != expected {args.items_sha256}", file=sys.stderr)
        return 1

    items = _load_jsonl(args.items)
    if not items:
        print(f"ERROR: no items loaded from {args.items}", file=sys.stderr)
        return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = args.out_dir / "teacher_rollouts.jsonl"

    if args.rebuild_only:
        all_rollouts = _load_jsonl(rollouts_path)
        manifest, _ = build_sft_v5_from_rollouts(
            items,
            all_rollouts,
            args.out_dir,
            teacher_model=teacher_label,
            provider=args.provider,
            teacher_license=teacher_license,
            items_sha256=actual_sha,
            b12_max_reasoning_tokens=args.b12_max_reasoning_tokens,
            b3_max_reasoning_tokens=args.b3_max_reasoning_tokens,
            max_winners_per_task=args.max_winners_per_task,
        )
        print("REBUILD_V5_OK:", json.dumps(manifest, indent=2, sort_keys=True), flush=True)
        return 0

    api_key: str | None = None
    key_env = args.api_key_env or ("OPENROUTER_API_KEY" if args.provider == "openrouter" else None)
    if key_env:
        api_key = os.environ.get(key_env)
        if args.provider == "openrouter" and not api_key:
            print(f"ERROR: {key_env} is required for --provider openrouter", file=sys.stderr)
            return 6

    extra_body: dict[str, Any] = {}
    extra_headers: dict[str, str] = {}
    if args.provider == "openrouter":
        extra_headers["HTTP-Referer"] = "https://github.com/Rooster-Cogburn77/halo"
        extra_headers["X-Title"] = "Nodehome Halo ft-nemotron"
        extra_body["usage"] = {"include": True}
    if args.reasoning_effort != "none":
        extra_body["reasoning"] = {"effort": args.reasoning_effort, "exclude": False}
    elif args.provider == "openrouter":
        extra_body["reasoning"] = {"exclude": False}

    sys_prompt = TEACHER_SYSTEM_PROMPT if args.teacher_system_prompt == "default" else None
    top_k = 0 if args.provider == "openrouter" else args.top_k

    if not args.resume and rollouts_path.exists():
        rollouts_path.unlink()

    existing_rollouts = _load_jsonl(rollouts_path) if args.resume else []
    existing_keys: set[tuple[str, int, int]] = {
        (r["item_id"], int(r.get("pass_num") or 1), int(r["seed"])) for r in existing_rollouts
    }
    strict_slugs = compute_strict_slugs(items)

    if args.mode == "pregate" or args.pregate_first:
        pregate_items = select_pregate_items(items, per_cell=args.pregate_per_cell)
        print(
            f"[teacher_trace_gen] running stratified pre-gate on {len(pregate_items)} items x {args.n_samples} Pass-1 rollouts "
            f"(model={args.model}, provider={args.provider}, license={teacher_license}, effort={args.reasoning_effort})...",
            flush=True,
        )
        sample_items(
            pregate_items,
            base_url=args.base_url,
            model=args.model,
            rollouts_path=rollouts_path,
            existing_keys=existing_keys,
            n_samples=args.n_samples,
            base_seed=args.base_seed,
            pass_num=1,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=top_k,
            b12_max_tokens=args.b12_max_tokens,
            b3_max_tokens=args.b3_max_tokens,
            max_workers=args.max_workers,
            timeout=args.timeout,
            max_retries=args.max_retries,
            api_key=api_key,
            default_system_prompt=sys_prompt,
            extra_body=extra_body or None,
            extra_headers=extra_headers or None,
        )
        if args.n_samples_pass2 > 0:
            run_pass2_star_on_misses(
                pregate_items,
                rollouts_path=rollouts_path,
                existing_keys=existing_keys,
                strict_slugs=strict_slugs,
                base_url=args.base_url,
                model=args.model,
                n_samples_pass2=args.n_samples_pass2,
                pass2_base_seed=args.pass2_base_seed,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=top_k,
                b12_max_tokens=args.b12_max_tokens,
                b3_max_tokens=args.b3_max_tokens,
                b12_max_reasoning_tokens=args.b12_max_reasoning_tokens,
                b3_max_reasoning_tokens=args.b3_max_reasoning_tokens,
                max_workers=args.max_workers,
                timeout=args.timeout,
                max_retries=args.max_retries,
                api_key=api_key,
                base_system_prompt=sys_prompt,
                extra_body=extra_body or None,
                extra_headers=extra_headers or None,
            )
        cur_rollouts = _load_jsonl(rollouts_path)
        pg_summary = summarize_rollouts(
            pregate_items,
            cur_rollouts,
            b12_max_reasoning_tokens=args.b12_max_reasoning_tokens,
            b3_max_reasoning_tokens=args.b3_max_reasoning_tokens,
            strict_slugs=strict_slugs,
        )
        pg_ok, pg_reasons = check_pregate(
            pg_summary,
            min_overall=args.pregate_min_overall,
            min_band=args.pregate_min_band,
            min_pass1_overall=args.pregate_min_pass1_overall,
            min_pass1_band=args.pregate_min_pass1_band,
            max_trunc=args.pregate_max_trunc,
            min_raw_cot=args.pregate_min_raw_cot,
        )
        pg_report = {
            "passed": pg_ok,
            "fail_reasons": pg_reasons,
            "teacher_model": teacher_label,
            "teacher_provider": args.provider,
            "teacher_license": teacher_license,
            "reasoning_effort": args.reasoning_effort,
            "teacher_system_prompt": args.teacher_system_prompt,
            "thresholds": {
                "min_overall": args.pregate_min_overall,
                "min_band": args.pregate_min_band,
                "min_pass1_overall": args.pregate_min_pass1_overall,
                "min_pass1_band": args.pregate_min_pass1_band,
                "max_trunc": args.pregate_max_trunc,
                "min_raw_cot": args.pregate_min_raw_cot,
            },
            "summary": pg_summary,
        }
        (args.out_dir / "pregate_summary.json").write_bytes(
            (json.dumps(pg_report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        print("PREGATE_REPORT:", json.dumps(pg_report, indent=2, sort_keys=True), flush=True)
        if not pg_ok:
            print(f"ERROR: pre-gate failed fast: {pg_reasons}", file=sys.stderr)
            return 3
        if args.mode == "pregate":
            return 0

    print(
        f"[teacher_trace_gen] running full Pass-1 sweep on {len(items)} items x {args.n_samples} rollouts (skipping {len(existing_keys)} done)...",
        flush=True,
    )
    sample_items(
        items,
        base_url=args.base_url,
        model=args.model,
        rollouts_path=rollouts_path,
        existing_keys=existing_keys,
        n_samples=args.n_samples,
        base_seed=args.base_seed,
        pass_num=1,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=top_k,
        b12_max_tokens=args.b12_max_tokens,
        b3_max_tokens=args.b3_max_tokens,
        max_workers=args.max_workers,
        timeout=args.timeout,
        max_retries=args.max_retries,
        api_key=api_key,
        default_system_prompt=sys_prompt,
        extra_body=extra_body or None,
        extra_headers=extra_headers or None,
    )
    if args.n_samples_pass2 > 0:
        run_pass2_star_on_misses(
            items,
            rollouts_path=rollouts_path,
            existing_keys=existing_keys,
            strict_slugs=strict_slugs,
            base_url=args.base_url,
            model=args.model,
            n_samples_pass2=args.n_samples_pass2,
            pass2_base_seed=args.pass2_base_seed,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=top_k,
            b12_max_tokens=args.b12_max_tokens,
            b3_max_tokens=args.b3_max_tokens,
            b12_max_reasoning_tokens=args.b12_max_reasoning_tokens,
            b3_max_reasoning_tokens=args.b3_max_reasoning_tokens,
            max_workers=args.max_workers,
            timeout=args.timeout,
            max_retries=args.max_retries,
            api_key=api_key,
            base_system_prompt=sys_prompt,
            extra_body=extra_body or None,
            extra_headers=extra_headers or None,
        )
    all_rollouts = _load_jsonl(rollouts_path)
    manifest, _ = build_sft_v5_from_rollouts(
        items,
        all_rollouts,
        args.out_dir,
        teacher_model=teacher_label,
        provider=args.provider,
        teacher_license=teacher_license,
        items_sha256=actual_sha,
        b12_max_reasoning_tokens=args.b12_max_reasoning_tokens,
        b3_max_reasoning_tokens=args.b3_max_reasoning_tokens,
        max_winners_per_task=args.max_winners_per_task,
    )
    print("TEACHER_V5_MANIFEST:", json.dumps(manifest, indent=2, sort_keys=True), flush=True)
    return 0 if manifest["sft_rows"] > 0 else 4


if __name__ == "__main__":
    raise SystemExit(main())
