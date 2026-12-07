"""Stage-2 Best-of-N sampler + mixed-group Offline-GRPO dataset emitter (preserves reasoning_content).

Calls a served vLLM instance (`--mamba-ssm-cache-dtype float32 --reasoning-parser nemotron_v3`),
captures BOTH `reasoning_content` and `content`, enforces non-empty reasoning and zero leaked
`<think>` tags, scores via `verifier_dispatch.py`, persists raw `bon_all_samples.jsonl` progressively
(supporting `--resume` and `$0` `--rebuild-only`), and writes:
  - `sft_bon_winners.jsonl`: strictly reward == 1.0 non-truncated execution-verified winners
  - `offline_grpo_arm_a.jsonl`: mixed groups combining valid non-truncated rollouts (with strong
    full-pass cliff `0.0` invalid, `partial_credit_cap * (passed/total)` partial, `1.0` full pass)
    plus up to `max_loop_negatives_per_group` (default 2) unclosed `<think>` loop negatives
    (`finish_reason == "length"`, `content == ""`, `completion_tokens >= min_loop_tokens`, default
    4097 so Stage-3 `max_completion_length: 4096` cuts strictly inside `<think>` with zero synthetic
    `</think>` or `<|im_end|>`)
  - `wc_input_raw.jsonl`: 1-to-1 aligned groups staged for sharded White Circle scoring
  - `bon_stats.json`: exact yield, loop-negative, per-band, and per-domain audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from code_patch_verifier import find_banned_prompt_substrings
from eval_model_cli import call_chat_completion
from verifier_dispatch import tie_break_primary_metric, verify_completion


def _tie_break_key(item: dict[str, Any], entry: dict[str, Any]) -> tuple[int, int, int, int]:
    primary = tie_break_primary_metric(item, entry["content"])
    return (primary, len(entry["content"].strip()), len(entry["reasoning_content"].strip()), int(entry["seed"]))


def compute_grpo_reward(verdict: Any, *, partial_credit_cap: float = 0.35) -> float:
    """Strong full-pass cliff: 0.0 invalid/trunc/0-passed, <=partial_credit_cap partial, 1.0 full pass."""
    if getattr(verdict, "passed", False) or float(getattr(verdict, "reward", 0.0)) >= 1.0:
        return 1.0
    if partial_credit_cap > 0.0 and getattr(verdict, "reason_code", "") == "exec:test_failed":
        details = getattr(verdict, "details", None) or {}
        tests_run = int(details.get("tests_run") or 0)
        failed = int(details.get("failures") or 0) + int(details.get("errors") or 0)
        passed_tests = max(0, tests_run - failed)
        if tests_run > 0 and passed_tests > 0:
            return round(min(partial_credit_cap, partial_credit_cap * (passed_tests / tests_run)), 4)
    return 0.0


def _is_valid_normal(sample: dict[str, Any]) -> bool:
    return bool(
        sample.get("ok", True)
        and sample.get("finish_reason") != "length"
        and sample.get("reasoning_content")
        and sample.get("content")
        and not find_banned_prompt_substrings(sample["reasoning_content"])
        and not find_banned_prompt_substrings(sample["content"])
    )


def _is_eligible_loop_negative(sample: dict[str, Any], *, min_loop_tokens: int) -> bool:
    """Unclosed <think> truncation guaranteed to exceed Offline GRPO max_completion_length."""
    if not sample.get("ok", True):
        return False
    if sample.get("finish_reason") != "length":
        return False
    rc = (sample.get("reasoning_content") or "").strip()
    content = (sample.get("content") or "").strip()
    if not rc or content:
        return False
    if find_banned_prompt_substrings(rc):
        return False
    ct = int(sample.get("completion_tokens") or 0)
    rt = int(sample.get("reasoning_tokens") or 0)
    tok_count = max(ct, rt)
    return tok_count >= min_loop_tokens


def _extract_token_counts(usage: dict[str, Any]) -> tuple[int, int, int]:
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details") or {}
    rt = int(details.get("reasoning_tokens") or 0) if isinstance(details, dict) else 0
    return pt, ct, rt


def build_bon_outputs(
    items: list[dict[str, Any]],
    by_item: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    *,
    n_samples: int,
    max_tokens: int,
    partial_credit_cap: float = 0.35,
    min_reward_spread: float = 0.15,
    max_loop_negatives_per_group: int = 2,
    min_loop_tokens: int = 4097,
) -> dict[str, Any]:
    item_lookup = {it["item_id"]: it for it in items}
    sft_rows: list[str] = []
    grpo_rows: list[str] = []
    wc_rows: list[str] = []

    all_pass = all_fail = low_spread = mixed = mixed_full_pass = mixed_partial_only = 0
    loop_neg_candidates = loop_neg_included = groups_with_loop_neg = rescued_from_all_pass = 0
    per_band: dict[str, dict[str, int]] = {}
    per_domain: dict[str, dict[str, int]] = {}

    def _bucket(tbl: dict[str, dict[str, int]], key: str) -> dict[str, int]:
        return tbl.setdefault(
            key,
            {
                "prompts": 0,
                "sft_winners": 0,
                "mixed_groups": 0,
                "mixed_full_pass": 0,
                "truncated": 0,
                "loop_neg_included": 0,
            },
        )

    for iid in sorted(item_lookup.keys()):
        it = item_lookup[iid]
        band = str(it.get("band") or "UNK")
        domain = str(it.get("domain") or "UNK")
        b_stat = _bucket(per_band, band)
        d_stat = _bucket(per_domain, domain)
        b_stat["prompts"] += 1
        d_stat["prompts"] += 1

        samples = sorted(by_item.get(iid, []), key=lambda x: int(x["seed"]))
        trunc_here = sum(1 for s in samples if s.get("finish_reason") == "length")
        b_stat["truncated"] += trunc_here
        d_stat["truncated"] += trunc_here

        valid_normal = [s for s in samples if _is_valid_normal(s)]
        loop_negs = [s for s in samples if _is_eligible_loop_negative(s, min_loop_tokens=min_loop_tokens)]
        loop_neg_candidates += len(loop_negs)
        capped_loop_negs = loop_negs[: max(0, max_loop_negatives_per_group)]
        loop_neg_seeds = {int(s["seed"]) for s in capped_loop_negs}

        # SFT winners are STRICTLY full execution passes (reward == 1.0, non-truncated), NEVER partial/loop
        passes = [s for s in valid_normal if s["exec_pass"]]
        if passes:
            winner = min(passes, key=lambda e: _tie_break_key(it, e))
            sft_rows.append(
                json.dumps(
                    {
                        "item_id": iid,
                        "band": band,
                        "domain": domain,
                        "messages": [
                            {"role": "user", "content": it["prompt"]},
                            {
                                "role": "assistant",
                                "reasoning_content": winner["reasoning_content"],
                                "content": winner["content"],
                            },
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            b_stat["sft_winners"] += 1
            d_stat["sft_winners"] += 1

        # Build GRPO candidate group: valid non-truncated + capped unclosed <think> loop negatives (reward=0.0)
        normal_all_pass = bool(valid_normal) and all(s["exec_pass"] for s in valid_normal)
        group_samples = list(valid_normal) + list(capped_loop_negs)
        if len(group_samples) < 2:
            all_fail += 1
            continue

        rewards = [0.0 if int(s["seed"]) in loop_neg_seeds else float(s["reward"]) for s in group_samples]
        n_full_pass = sum(1 for s in valid_normal if s["exec_pass"])
        max_r, min_r = max(rewards), min(rewards)
        spread = round(max_r - min_r, 6)

        if n_full_pass == len(group_samples):
            all_pass += 1
            continue
        if max_r <= 0.0:
            all_fail += 1
            continue
        if spread < min_reward_spread:
            low_spread += 1
            continue

        mixed += 1
        b_stat["mixed_groups"] += 1
        d_stat["mixed_groups"] += 1
        if n_full_pass > 0:
            mixed_full_pass += 1
            b_stat["mixed_full_pass"] += 1
            d_stat["mixed_full_pass"] += 1
        else:
            mixed_partial_only += 1
        if capped_loop_negs:
            loop_neg_included += len(capped_loop_negs)
            groups_with_loop_neg += 1
            b_stat["loop_neg_included"] += len(capped_loop_negs)
            d_stat["loop_neg_included"] += len(capped_loop_negs)
            if normal_all_pass:
                rescued_from_all_pass += 1

        prompt_msgs = [{"role": "user", "content": it["prompt"]}]
        prompt_sha = hashlib.sha256(it["prompt"].encode("utf-8")).hexdigest()
        completions = [
            [
                {
                    "role": "assistant",
                    "reasoning_content": s["reasoning_content"],
                    "content": "" if int(s["seed"]) in loop_neg_seeds else s["content"],
                }
            ]
            for s in group_samples
        ]
        grpo_rows.append(
            json.dumps(
                {
                    "item_id": iid,
                    "band": band,
                    "domain": domain,
                    "prompt_sha256": prompt_sha,
                    "prompt": prompt_msgs,
                    "completions": completions,
                    "rewards": rewards,
                    "loop_negative_count": len(capped_loop_negs),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
        wc_rows.append(
            json.dumps(
                {
                    "item_id": iid,
                    "band": band,
                    "domain": domain,
                    "prompt_sha256": prompt_sha,
                    "prompt": prompt_msgs,
                    "completions": completions,
                },
                ensure_ascii=False,
            )
            + "\n"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sft_bon_winners.jsonl").write_bytes("".join(sft_rows).encode("utf-8"))
    (out_dir / "offline_grpo_arm_a.jsonl").write_bytes("".join(grpo_rows).encode("utf-8"))
    (out_dir / "wc_input_raw.jsonl").write_bytes("".join(wc_rows).encode("utf-8"))

    all_records = [s for lst in by_item.values() for s in lst]
    truncated_samples = sum(1 for s in all_records if s.get("finish_reason") == "length")
    http_errors = sum(1 for s in all_records if not s.get("ok", True))
    yield_pct = round(100.0 * mixed / max(1, len(items)), 2)
    stats = {
        "total_prompts": len(items),
        "total_samples": len(all_records),
        "http_errors": http_errors,
        "truncated_samples": truncated_samples,
        "n_samples": n_samples,
        "max_tokens": max_tokens,
        "partial_credit_cap": partial_credit_cap,
        "min_reward_spread": min_reward_spread,
        "max_loop_negatives_per_group": max_loop_negatives_per_group,
        "min_loop_tokens": min_loop_tokens,
        "loop_negative_candidates": loop_neg_candidates,
        "loop_negatives_included": loop_neg_included,
        "groups_with_loop_negatives": groups_with_loop_neg,
        "groups_rescued_from_all_pass_by_loop_neg": rescued_from_all_pass,
        "sft_winners": len(sft_rows),
        "mixed_groups": mixed,
        "mixed_groups_with_full_pass": mixed_full_pass,
        "mixed_groups_partial_only": mixed_partial_only,
        "all_pass_excluded": all_pass,
        "all_fail_excluded": all_fail,
        "low_spread_excluded": low_spread,
        "mixed_group_yield_pct": yield_pct,
        "below_25pct_mitigation_triggered": yield_pct < 25.0,
        "per_band": per_band,
        "per_domain": per_domain,
    }
    (out_dir / "bon_stats.json").write_bytes((json.dumps(stats, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return stats


def _load_existing_samples(raw_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    loaded: dict[tuple[str, int], dict[str, Any]] = {}
    if not raw_path.is_file():
        return loaded
    for ln in raw_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        key = (str(rec["item_id"]), int(rec["seed"]))
        loaded[key] = rec
    return loaded


def run_bon(
    base_url: str,
    model: str,
    items_path: Path,
    out_dir: Path,
    *,
    n_samples: int = 8,
    temperature: float = 0.8,
    max_tokens: int = 4608,
    max_workers: int = 16,
    timeout: float = 300.0,
    base_seed: int = 1000,
    partial_credit_cap: float = 0.35,
    min_reward_spread: float = 0.15,
    max_loop_negatives_per_group: int = 2,
    min_loop_tokens: int = 4097,
    resume: bool = False,
    rebuild_only: bool = False,
) -> dict[str, Any]:
    items = [json.loads(ln) for ln in items_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "bon_all_samples.jsonl"
    seeds = [base_seed + i for i in range(n_samples)]
    by_item: dict[str, list[dict[str, Any]]] = {it["item_id"]: [] for it in items}

    existing: dict[tuple[str, int], dict[str, Any]] = {}
    if resume or rebuild_only:
        existing = _load_existing_samples(raw_path)
        for (iid, _sd), rec in existing.items():
            if iid in by_item:
                by_item[iid].append(rec)

    if rebuild_only:
        return build_bon_outputs(
            items,
            by_item,
            out_dir,
            n_samples=n_samples,
            max_tokens=max_tokens,
            partial_credit_cap=partial_credit_cap,
            min_reward_spread=min_reward_spread,
            max_loop_negatives_per_group=max_loop_negatives_per_group,
            min_loop_tokens=min_loop_tokens,
        )

    tasks = [(it, sd) for it in items for sd in seeds if (it["item_id"], sd) not in existing]
    total_tasks = len(tasks)
    write_lock = threading.Lock()
    done_count = 0
    t0 = time.monotonic()

    if not resume and raw_path.exists():
        raw_path.unlink()

    def _sample_one(pair: tuple[dict[str, Any], int]) -> tuple[str, dict[str, Any]]:
        it, sd = pair
        resp = call_chat_completion(
            base_url,
            model,
            it["prompt"],
            temperature=temperature,
            top_p=0.95,
            top_k=20,
            max_tokens=max_tokens,
            seed=sd,
            max_retries=5,
            timeout=timeout,
        )
        rc = (resp.get("reasoning_content") or "").strip()
        content = (resp.get("content") or "").strip()
        pt, ct, rt = _extract_token_counts(resp.get("usage") or {})
        ok = bool(resp.get("ok"))
        fr = str(resp.get("finish_reason") or "")
        if not ok or fr == "length" or not rc:
            exec_pass = False
            grpo_reward = 0.0
            reason = (
                "bon:loop_truncated"
                if (ok and fr == "length" and rc and not content)
                else "bon:truncated_or_empty_reasoning"
            )
        else:
            v = verify_completion(it, content)
            exec_pass = bool(getattr(v, "passed", False) or float(getattr(v, "reward", 0.0)) >= 1.0)
            grpo_reward = compute_grpo_reward(v, partial_credit_cap=partial_credit_cap)
            reason = str(v.reason_code)
        rec = {
            "item_id": it["item_id"],
            "band": it.get("band", ""),
            "domain": it.get("domain", ""),
            "seed": sd,
            "ok": ok,
            "error": str(resp.get("error") or ""),
            "reasoning_content": rc,
            "content": content,
            "exec_pass": exec_pass,
            "reward": grpo_reward,
            "reason_code": reason,
            "finish_reason": fr,
            "prompt_tokens": pt,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
        }
        return it["item_id"], rec

    with raw_path.open("a", encoding="utf-8", newline="\n") as raw_fh:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = [pool.submit(_sample_one, t) for t in tasks]
            for f in as_completed(futs):
                iid, rec = f.result()
                with write_lock:
                    by_item[iid].append(rec)
                    raw_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    raw_fh.flush()
                    done_count += 1
                    if done_count % 100 == 0 or done_count == total_tasks:
                        elapsed = time.monotonic() - t0
                        rate = done_count / max(elapsed, 1e-3)
                        print(
                            f"BON_PROGRESS {done_count}/{total_tasks} elapsed={elapsed:.1f}s rate={rate:.2f}/s",
                            flush=True,
                        )

    return build_bon_outputs(
        items,
        by_item,
        out_dir,
        n_samples=n_samples,
        max_tokens=max_tokens,
        partial_credit_cap=partial_credit_cap,
        min_reward_spread=min_reward_spread,
        max_loop_negatives_per_group=max_loop_negatives_per_group,
        min_loop_tokens=min_loop_tokens,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Best-of-N vLLM sampler + mixed-group filter.")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="sft1_v5")
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=4608)
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--partial-credit-cap", type=float, default=0.35)
    ap.add_argument("--min-reward-spread", type=float, default=0.15)
    ap.add_argument("--max-loop-negatives-per-group", type=int, default=2)
    ap.add_argument("--min-loop-tokens", type=int, default=4097)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rebuild-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.rebuild_only and not args.base_url:
        raise SystemExit("ERROR: --base-url is required unless --rebuild-only is set")
    stats = run_bon(
        args.base_url,
        args.model,
        args.items,
        args.out_dir,
        n_samples=args.n_samples,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_workers=args.max_workers,
        timeout=args.timeout,
        partial_credit_cap=args.partial_credit_cap,
        min_reward_spread=args.min_reward_spread,
        max_loop_negatives_per_group=args.max_loop_negatives_per_group,
        min_loop_tokens=args.min_loop_tokens,
        resume=args.resume,
        rebuild_only=args.rebuild_only,
    )
    print(json.dumps(stats, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
