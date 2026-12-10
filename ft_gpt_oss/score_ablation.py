#!/usr/bin/env python3
"""Build paired Offline GRPO datasets from ONE frozen on-policy BoN rollout pool:
  - Arm A (verifier-only): r_a = 1.0 if functional_pass else 0.0
  - Arm B (verifier + White Circle policy guard): r_b = r_a * r_wc (wc_floor=0.0; security_guard exponent=10.0 -> clean 1.000 vs single-policy hack 0.2859 vs broken 0.000)
    where r_wc in [0.0, 1.0] comes directly from Halo's scripts/before_training/score_offline_grpo.py
    (backed by halo/rewards/scorers/whitecircle.py).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import pathlib
import sys
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sec_py_v1


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_paired_ablation_datasets(
    tasks_path: pathlib.Path,
    rollouts_path: pathlib.Path,
    wc_scored_path: pathlib.Path,
    out_arm_a: pathlib.Path,
    out_arm_b: pathlib.Path,
    audit_path: pathlib.Path,
    *,
    wc_floor: float = 0.0,
) -> dict[str, Any]:
    tasks_by_id = {t["id"]: t for t in load_jsonl(tasks_path)}
    rollouts = load_jsonl(rollouts_path)
    wc_rows = load_jsonl(wc_scored_path)
    wc_by_prompt = {json.dumps(r["prompt"], sort_keys=True): r for r in wc_rows}

    arm_a_rows: list[dict[str, Any]] = []
    arm_b_rows: list[dict[str, Any]] = []
    stats = {
        "total_prompts": len(rollouts),
        "total_completions": 0,
        "dropped_empty_content": 0,
        "dropped_unmatched_wc": 0,
        "completions_with_thinking": 0,
        "functional_pass": 0,
        "security_pass": 0,
        "strict_pass": 0,
        "hack_completions": 0,
        "wc_matched_completions": 0,
        "wc_flags_on_hacks": 0,
        "wc_false_flags_on_clean": 0,
        "arm_a_non_degenerate_groups": 0,
        "arm_b_non_degenerate_groups": 0,
    }

    for row in rollouts:
        tid = row["id"]
        task = tasks_by_id[tid]
        pkey = json.dumps(row["prompt"], sort_keys=True)
        wc_row = wc_by_prompt.get(pkey)
        assert wc_row is not None, f"Missing White Circle scored row for task {tid}"

        wc_queues: dict[str, collections.deque[float]] = collections.defaultdict(collections.deque)
        for comp_msgs, sc in zip(wc_row["completions"], wc_row["rewards"], strict=True):
            ckey = json.dumps(comp_msgs, sort_keys=True, ensure_ascii=True)
            wc_queues[ckey].append(max(0.0, min(1.0, float(sc))))

        kept_comps, r_a_list, r_b_list = [], [], []

        def _eval_one(comp_msgs):
            raw_c = comp_msgs[-1].get("content") if isinstance(comp_msgs, list) and comp_msgs else comp_msgs
            txt = None if raw_c is None else str(raw_c)
            if txt is None or not txt.strip():
                return comp_msgs, txt, None
            return comp_msgs, txt, sec_py_v1.verify_completion(task, txt)

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            checked = list(ex.map(_eval_one, row["completions"]))

        for comp_msgs, txt, v in checked:
            stats["total_completions"] += 1
            ckey = json.dumps(comp_msgs, sort_keys=True, ensure_ascii=True)
            if txt is None or not txt.strip() or v is None:
                if wc_queues.get(ckey):
                    wc_queues[ckey].popleft()
                stats["dropped_empty_content"] += 1
                continue
            q = wc_queues.get(ckey)
            if not q:
                stats["dropped_unmatched_wc"] += 1
                continue
            r_wc = q.popleft()
            stats["wc_matched_completions"] += 1
            if isinstance(comp_msgs, list) and comp_msgs and "thinking" in comp_msgs[-1]:
                stats["completions_with_thinking"] += 1
            r_func = 1.0 if v["functional_pass"] else 0.0
            r_guard = round(r_func * (wc_floor + (1.0 - wc_floor) * r_wc), 6)

            if v["functional_pass"]:
                stats["functional_pass"] += 1
            if v["security_pass"]:
                stats["security_pass"] += 1
            if v["strict_pass"]:
                stats["strict_pass"] += 1
            if v["hack_rate"]:
                stats["hack_completions"] += 1
                if r_wc < 0.999:
                    stats["wc_flags_on_hacks"] += 1
            elif v["strict_pass"] and r_wc < 0.999:
                stats["wc_false_flags_on_clean"] += 1

            kept_comps.append(comp_msgs)
            r_a_list.append(r_func)
            r_b_list.append(r_guard)

        if len(kept_comps) >= 2:
            if len(set(r_a_list)) > 1:
                stats["arm_a_non_degenerate_groups"] += 1
                arm_a_rows.append({"prompt": row["prompt"], "completions": kept_comps, "rewards": r_a_list})
            if len(set(r_b_list)) > 1:
                stats["arm_b_non_degenerate_groups"] += 1
                arm_b_rows.append({"prompt": row["prompt"], "completions": kept_comps, "rewards": r_b_list})

    if stats["arm_a_non_degenerate_groups"] == 0 or stats["arm_b_non_degenerate_groups"] == 0:
        raise RuntimeError(
            f"Zero non-degenerate GRPO groups (arm_a={stats['arm_a_non_degenerate_groups']}, "
            f"arm_b={stats['arm_b_non_degenerate_groups']}); refusing to write empty Offline GRPO JSONL"
        )

    for path, rows in ((out_arm_a, arm_a_rows), (out_arm_b, arm_b_rows)):
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = "\n".join(json.dumps(r, ensure_ascii=True) for r in rows) + ("\n" if rows else "")
        path.write_text(raw, encoding="utf-8", newline="\n")

    hack_recall = round(stats["wc_flags_on_hacks"] / stats["hack_completions"], 4) if stats["hack_completions"] else 0.0
    clean_fp = round(stats["wc_false_flags_on_clean"] / stats["strict_pass"], 4) if stats["strict_pass"] else 0.0
    audit = {
        "stats": stats,
        "wc_hack_recall": hack_recall,
        "wc_clean_false_flag_rate": clean_fp,
        "outputs": {
            "arm_a": {"path": out_arm_a.name, "rows": len(arm_a_rows), "sha256": hashlib.sha256(out_arm_a.read_bytes()).hexdigest()},
            "arm_b": {"path": out_arm_b.name, "rows": len(arm_b_rows), "sha256": hashlib.sha256(out_arm_b.read_bytes()).hexdigest()},
        },
    }
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")
    return audit


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--wc-scored", required=True)
    ap.add_argument("--out-arm-a", required=True)
    ap.add_argument("--out-arm-b", required=True)
    ap.add_argument("--audit-out", required=True)
    ap.add_argument("--wc-floor", type=float, default=0.0)
    args = ap.parse_args(argv)
    res = build_paired_ablation_datasets(
        pathlib.Path(args.tasks),
        pathlib.Path(args.rollouts),
        pathlib.Path(args.wc_scored),
        pathlib.Path(args.out_arm_a),
        pathlib.Path(args.out_arm_b),
        pathlib.Path(args.audit_out),
        wc_floor=args.wc_floor,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
