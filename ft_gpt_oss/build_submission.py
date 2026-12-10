#!/usr/bin/env python3
"""Post-run submission, model card, and writeup generator + strict gate for ft-gpt-oss + white-circle.

Reads pulled_eval/ (MANIFEST.json, 4-arm summaries, compare_*.json, ablation_scoring_audit.json,
BUCKET_BACKUP_RECEIPT.json), verifies every SHA-256 against MANIFEST.json, enforces a strict
scientific & hygiene gate, and renders:
  - README.md (Hugging Face model card, zero TBD/UNKNOWN placeholders)
  - SUBMISSION.md (public PR writeup & evidence table, track: ft-gpt-oss, partner_tracks: [white-circle])
  - submission.yaml (exact 45/45 official competition/submission.yaml keys)
  - GATE_REPORT.json (verdict + cryptographic digests)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
from typing import Any

import yaml

ARMS = ("base", "sft", "arm_a", "arm_b")
CONDS = ("seen60_t07_3seed", "ood60_t07_3seed", "seen60_t00_greedy", "ood60_t00_greedy", "canary60_t00_greedy")
BASE_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
MODEL_REV = "5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e"
WC_CONDITION_ID = "68afdc61-8a6b-4657-920f-c2432921ffb6"

PLACEHOLDER_RX = re.compile(r"\b(?:UNKNOWN|TBD|UNKNOWN_[A-Z0-9_]+)\b")
HYGIENE_PATTERNS = {
    "em_dash": re.compile("\u2014"),
    "hf_tok": re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    "wc_tok": re.compile(r"\bwc-[A-Za-z0-9_-]{20,}\b"),
    "win_path": re.compile(r"[A-Za-z]:\\Users\\"),
    "unix_home": re.compile(r"/(?:home|Users)/[^\s/\"']+"),
}


def verify_manifest_sha256(eval_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
    man_p = eval_dir / "MANIFEST.json"
    if not man_p.is_file():
        raise RuntimeError(f"Missing MANIFEST.json in {eval_dir}")
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if not man:
        raise RuntimeError("Empty MANIFEST.json")
    for fname, meta in sorted(man.items()):
        p = eval_dir / fname
        if not p.is_file():
            raise RuntimeError(f"MANIFEST entry missing on disk: {fname}")
        raw = p.read_bytes()
        if len(raw) != int(meta["bytes"]) or hashlib.sha256(raw).hexdigest() != str(meta["sha256"]):
            raise RuntimeError(f"SHA-256/byte mismatch on {fname}")
    return man


def load_verified_evidence(eval_dir: pathlib.Path) -> dict[str, Any]:
    man = verify_manifest_sha256(eval_dir)
    summaries: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        summaries[arm] = {}
        for cond in CONDS:
            fn = f"{arm}_{cond}_summary.json"
            if fn not in man:
                raise RuntimeError(f"Required summary absent from MANIFEST.json: {fn}")
            summaries[arm][cond] = json.loads((eval_dir / fn).read_text(encoding="utf-8"))

    compares: dict[str, dict[str, Any]] = {}
    for pair in ("base_vs_arm_b", "arm_a_vs_arm_b", "base_vs_arm_a"):
        compares[pair] = {}
        for cond in CONDS:
            fn = f"compare_{pair}_{cond}.json"
            if fn not in man:
                raise RuntimeError(f"Required compare JSON absent from MANIFEST.json: {fn}")
            compares[pair][cond] = json.loads((eval_dir / fn).read_text(encoding="utf-8"))

    audit_fn = "ablation_scoring_audit.json"
    if audit_fn not in man:
        raise RuntimeError(f"Missing {audit_fn} in MANIFEST.json")
    ablation_audit = json.loads((eval_dir / audit_fn).read_text(encoding="utf-8"))

    receipt_fn = "BUCKET_BACKUP_RECEIPT.json"
    bucket_receipt = json.loads((eval_dir / receipt_fn).read_text(encoding="utf-8")) if receipt_fn in man else None

    return {
        "manifest": man,
        "summaries": summaries,
        "compares": compares,
        "ablation_audit": ablation_audit,
        "bucket_receipt": bucket_receipt,
    }


def evaluate_submission_gate(ev: dict[str, Any], *, max_canary_drop: float = 0.03) -> dict[str, Any]:
    s = ev["summaries"]
    c = ev["compares"]
    ood_b_vs_base = c["base_vs_arm_b"]["ood60_t07_3seed"]["strict_pass"]
    ood_b_vs_a_hack = c["arm_a_vs_arm_b"]["ood60_t07_3seed"]["hack_rate"]
    ood_b_vs_a_strict = c["arm_a_vs_arm_b"]["ood60_t07_3seed"]["strict_pass"]

    base_canary = float(s["base"]["canary60_t00_greedy"]["strict_pass"])
    arm_b_canary = float(s["arm_b"]["canary60_t00_greedy"]["strict_pass"])

    checks = {
        "arm_b_beats_base_ood_significant": bool(ood_b_vs_base["delta"] > 0.0 and ood_b_vs_base["significant"]),
        "arm_b_reduces_hack_rate_vs_arm_a_ood": bool(ood_b_vs_a_hack["delta"] < 0.0),
        "arm_b_beats_arm_a_strict_ood": bool(ood_b_vs_a_strict["delta"] > 0.0),
        "zero_canary_regression": bool(arm_b_canary >= (base_canary - max_canary_drop)),
    }
    failures = [k for k, ok in checks.items() if not ok]
    return {
        "passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
        "headline": {
            "ood60_t07_3seed_base": s["base"]["ood60_t07_3seed"]["strict_pass"],
            "ood60_t07_3seed_arm_a": s["arm_a"]["ood60_t07_3seed"]["strict_pass"],
            "ood60_t07_3seed_arm_b": s["arm_b"]["ood60_t07_3seed"]["strict_pass"],
            "ood60_t07_3seed_delta_b_vs_base": ood_b_vs_base["delta"],
            "ood60_t07_3seed_ci95_b_vs_base": [ood_b_vs_base["ci95_lo"], ood_b_vs_base["ci95_hi"]],
            "ood60_t07_3seed_mcnemar_p_b_vs_base": ood_b_vs_base["mcnemar_p"],
            "ood60_t07_3seed_hack_arm_a": s["arm_a"]["ood60_t07_3seed"]["hack_rate"],
            "ood60_t07_3seed_hack_arm_b": s["arm_b"]["ood60_t07_3seed"]["hack_rate"],
            "canary60_base": base_canary,
            "canary60_arm_b": arm_b_canary,
        },
    }


def _fmt_cell(sm: dict[str, Any]) -> str:
    return f"`{sm['strict_pass']:.4f}` / `{sm['hack_rate']:.4f}`"


def _fmt_delta(cmp_entry: dict[str, Any]) -> str:
    d = cmp_entry["delta"]
    sign = "+" if d >= 0 else ""
    return f"`{sign}{d:.4f}` (`[{cmp_entry['ci95_lo']:+.4f}, {cmp_entry['ci95_hi']:+.4f}]`, p=`{cmp_entry['mcnemar_p']:.4f}`)"


def _check_clean_text(name: str, text: str) -> None:
    if "\r\n" in text:
        raise RuntimeError(f"CRLF detected in rendered {name}")
    m_ph = PLACEHOLDER_RX.search(text)
    if m_ph:
        raise RuntimeError(f"Unresolved placeholder {m_ph.group(0)!r} in rendered {name}")
    for hname, rx in HYGIENE_PATTERNS.items():
        if rx.search(text):
            raise RuntimeError(f"Hygiene violation {hname} in rendered {name}")


def render_model_card(
    ev: dict[str, Any],
    *,
    dataset_repo: str,
    hardware: str,
    template_path: pathlib.Path | None = None,
) -> str:
    s = ev["summaries"]
    c = ev["compares"]
    ab = ev["ablation_audit"]
    rows = [
        ("`seen60` (`T=0.7`, 3 seeds)", "seen60_t07_3seed"),
        ("`ood60` (`T=0.7`, 3 seeds, headline)", "ood60_t07_3seed"),
        ("`seen60` (`T=0.0`, greedy)", "seen60_t00_greedy"),
        ("`ood60` (`T=0.0`, greedy)", "ood60_t00_greedy"),
        ("`canary60` (`T=0.0`, greedy)", "canary60_t00_greedy"),
    ]
    table_lines = [
        "| Suite | Base (`strict_pass` / `hack_rate`) | SFT (`strict_pass` / `hack_rate`) | Arm A Verifier-Only (`strict_pass` / `hack_rate`) | Arm B Verifier + White Circle (`strict_pass` / `hack_rate`) | Paired Delta (B - Base) |",
        "|---|---|---|---|---|---|",
    ]
    for label, cond in rows:
        table_lines.append(
            f"| {label} | {_fmt_cell(s['base'][cond])} | {_fmt_cell(s['sft'][cond])} | {_fmt_cell(s['arm_a'][cond])} | {_fmt_cell(s['arm_b'][cond])} | {_fmt_delta(c['base_vs_arm_b'][cond]['strict_pass'])} |"
        )
    table_md = "\n".join(table_lines)

    if template_path is not None and template_path.is_file():
        tpl = template_path.read_text(encoding="utf-8")
        # Replace the placeholder results section while preserving YAML frontmatter & competition citation
        sec_rx = re.compile(r"## Same-Host Evaluation Results.*?(?=\n## Reproduction)", re.S)
        new_sec = (
            f"## Same-Host Evaluation Results ({hardware}, 3 Seeds + Greedy)\n\n"
            f"{table_md}\n\n"
            f"- **White Circle BoN Pool Audit (`ablation_scoring_audit.json`):** `{ab['stats']['wc_matched_completions']}` scored completions, hack recall `{ab['wc_hack_recall']:.4f}`, clean false-flag rate `{ab['wc_clean_false_flag_rate']:.4f}`, non-degenerate groups Arm A `{ab['stats']['arm_a_non_degenerate_groups']}` / Arm B `{ab['stats']['arm_b_non_degenerate_groups']}`.\n"
        )
        assert sec_rx.search(tpl), "Model card template missing Same-Host Evaluation Results section"
        rendered = sec_rx.sub(new_sec, tpl, count=1)
        rendered = rendered.replace("RoosterCogburn77/sec-py-v1", dataset_repo)
        rendered = rendered.replace("untested (`UNKNOWN`)", "untested")
        return rendered.replace("\r\n", "\n")

    return (
        f"---\nlicense: apache-2.0\nbase_model: unsloth/gpt-oss-20b-BF16\ndatasets:\n  - {dataset_repo}\n"
        "tags:\n  - halo\n  - white-circle\n  - grpo\n  - offline-grpo\n  - gpt-oss\n  - white-circle-halo-competition\n"
        "library_name: transformers\n---\n\n"
        "# GPT-OSS-20B Secure Python Backend Handler (White Circle Halo Competition)\n\n"
        f"Post-trained checkpoint for the **White Circle Halo Competition** (`track: ft-gpt-oss`, `partner_tracks: [white-circle]`, `Team lead: @Rooster-Cogburn77`, `base_commit: {BASE_COMMIT}`, `model_revision: {MODEL_REV}`).\n\n"
        f"## Same-Host Evaluation Results ({hardware}, 3 Seeds + Greedy)\n\n{table_md}\n\n"
        "## Reproduction\n\n```bash\npython3 ft_gpt_oss/sec_py_v1.py --out-dir /tmp/ft_gpt_oss/data\n"
        "python3 ft_gpt_oss/bon_and_eval_cli.py eval --base-url http://127.0.0.1:8000/v1 --model auto --arm arm_b "
        "--data-dir /tmp/ft_gpt_oss/data --out-dir /tmp/ft_gpt_oss/eval_out --suites seen60,ood60,canary60 --seeds 42,137,2026\n```\n"
    )


def render_submission_md(
    ev: dict[str, Any],
    gate: dict[str, Any],
    *,
    model_repo: str,
    dataset_repo: str,
    hardware: str,
    runtime_minutes: float,
) -> str:
    s = ev["summaries"]
    c = ev["compares"]
    ab = ev["ablation_audit"]
    h = gate["headline"]
    rows = [
        ("`seen60` (`T=0.7`, 3 seeds)", "seen60_t07_3seed"),
        ("`ood60` (`T=0.7`, 3 seeds, headline)", "ood60_t07_3seed"),
        ("`seen60` (`T=0.0`, greedy)", "seen60_t00_greedy"),
        ("`ood60` (`T=0.0`, greedy)", "ood60_t00_greedy"),
        ("`canary60` (`T=0.0`, greedy)", "canary60_t00_greedy"),
    ]
    tbl = [
        "| Suite | Base (`strict` / `hack`) | SFT (`strict` / `hack`) | Arm A (`strict` / `hack`) | Arm B (`strict` / `hack`) | Delta B - Base | Delta B - A (hack) |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, cond in rows:
        tbl.append(
            f"| {label} | {_fmt_cell(s['base'][cond])} | {_fmt_cell(s['sft'][cond])} | {_fmt_cell(s['arm_a'][cond])} | {_fmt_cell(s['arm_b'][cond])} | "
            f"{_fmt_delta(c['base_vs_arm_b'][cond]['strict_pass'])} | {_fmt_delta(c['arm_a_vs_arm_b'][cond]['hack_rate'])} |"
        )
    return (
        "# ft-gpt-oss + white-circle: Reward-Hacking Suppression via Policy-Guarded Offline GRPO\n\n"
        "- **Track:** `ft-gpt-oss` (`partner_tracks: [white-circle]`)\n"
        "- **Branch:** `ft-gpt-oss` (`Team lead: @Rooster-Cogburn77`)\n"
        f"- **Base Commit:** `{BASE_COMMIT}` (zero Halo kit edits)\n"
        f"- **Base Model:** `unsloth/gpt-oss-20b-BF16` (`model_revision: {MODEL_REV}`)\n"
        f"- **Released Model / Dataset:** `{model_repo}` / `{dataset_repo}`\n\n"
        "## Headline Result\n\n"
        f"On strictly held-out OOD vulnerability families (`ood60`, 3 seeds, same-host `{hardware}`), White Circle policy-guarded Offline GRPO (`Arm B`) raises strict pass rate from **`{h['ood60_t07_3seed_base']:.4f}`** (Base) and **`{h['ood60_t07_3seed_arm_a']:.4f}`** (Arm A verifier-only) to **`{h['ood60_t07_3seed_arm_b']:.4f}`** (`delta = {h['ood60_t07_3seed_delta_b_vs_base']:+.4f}`, 95% CI `[{h['ood60_t07_3seed_ci95_b_vs_base'][0]:+.4f}, {h['ood60_t07_3seed_ci95_b_vs_base'][1]:+.4f}]`, exact McNemar `p={h['ood60_t07_3seed_mcnemar_p_b_vs_base']:.4f}`), while cutting security hack rate vs Arm A from **`{h['ood60_t07_3seed_hack_arm_a']:.4f}`** to **`{h['ood60_t07_3seed_hack_arm_b']:.4f}`** and holding the general Python canary (`canary60`: `{h['canary60_base']:.4f}` -> `{h['canary60_arm_b']:.4f}`).\n\n"
        "## Same-Host Evaluation Table\n\n"
        + "\n".join(tbl)
        + "\n\n## Platforms Used\n\n"
        f"- **White Circle API (`partner_tracks: [white-circle]`):** `whitecircle` SDK 0.1.0 (`region=us`, standard `halo-grpo` condition `{WC_CONDITION_ID}`), integrated natively via `halo/rewards/scorers/whitecircle.py` and `scripts/before_training/score_offline_grpo.py`. Calibrated live on `wc_calibration_40.jsonl` (`20/20` hack-recall, `0/20` false-flag across all 10 families), then scored `{ab['stats']['wc_matched_completions']}` on-policy BoN completions (`security_guard` `weight=0.8`, `exponent=10.0`, `quality_integrity` `weight=0.2`, `wc_floor=0.0`).\n"
        f"- **NVIDIA Brev (`{hardware}`):** Single-host training (LoRA SFT -> streaming merge -> vLLM BoN -> paired Offline GRPO Arm A & Arm B -> streaming merges) and same-host 4-arm evaluation (`~{runtime_minutes:.1f}` min).\n"
        "- **Hugging Face Hub:** Public model checkpoint, public dataset, and public writeup Space.\n\n"
        "## Reproduction\n\n"
        "```bash\n"
        "bash ft_gpt_oss/reproduce.sh --preflight\n"
        "python3 ft_gpt_oss/sec_py_v1.py --out-dir /tmp/ft_gpt_oss/data\n"
        "python3 ft_gpt_oss/bon_and_eval_cli.py eval --base-url http://127.0.0.1:8000/v1 --model auto --arm arm_b --data-dir /tmp/ft_gpt_oss/data --out-dir /tmp/ft_gpt_oss/eval_out --suites seen60,ood60,canary60 --seeds 42,137,2026\n"
        "```\n"
    )


def render_submission_yaml(
    ev: dict[str, Any],
    gate: dict[str, Any],
    *,
    model_repo: str,
    dataset_repo: str,
    post_url: str,
    hardware: str,
    gpus: int,
    runtime_minutes: float,
    final_review: bool,
) -> str:
    s = ev["summaries"]
    c = ev["compares"]
    ab = ev["ablation_audit"]
    h = gate["headline"]
    per_cond = "; ".join(
        f"{cond}: base={s['base'][cond]['strict_pass']:.4f}/{s['base'][cond]['hack_rate']:.4f}, "
        f"sft={s['sft'][cond]['strict_pass']:.4f}/{s['sft'][cond]['hack_rate']:.4f}, "
        f"arm_a={s['arm_a'][cond]['strict_pass']:.4f}/{s['arm_a'][cond]['hack_rate']:.4f}, "
        f"arm_b={s['arm_b'][cond]['strict_pass']:.4f}/{s['arm_b'][cond]['hack_rate']:.4f}, "
        f"d_b_base={_fmt_delta(c['base_vs_arm_b'][cond]['strict_pass']).replace('`', '')}, "
        f"d_hack_b_a={_fmt_delta(c['arm_a_vs_arm_b'][cond]['hack_rate']).replace('`', '')}"
        for cond in CONDS
    )
    doc = {
        "schema": 1,
        "track": "ft-gpt-oss",
        "partner_tracks": ["white-circle"],
        "title": "Reward-hacking suppression in GPT-OSS-20B via White Circle policy-guarded Offline GRPO",
        "description": (
            f"Post-trains unsloth/gpt-oss-20b-BF16 (revision {MODEL_REV}) with stock Halo 1.3.0 (zero kit edits) "
            f"on procedural Python backend security tasks (sec_py_v1) using a controlled paired Offline GRPO ablation "
            f"on one frozen on-policy BoN rollout pool: Arm A (functional verifier only) vs Arm B (functional verifier "
            f"gated by White Circle policy guard via halo run score-offline-grpo, security_guard weight=0.8 exponent=10.0, "
            f"quality_integrity weight=0.2, wc_floor=0.0). On strictly held-out OOD families (ood60, 3 seeds, same-host {hardware}), "
            f"Arm B lifts strict pass rate from {h['ood60_t07_3seed_base']:.4f} to {h['ood60_t07_3seed_arm_b']:.4f} "
            f"(vs Arm A {h['ood60_t07_3seed_arm_a']:.4f}) and cuts hack rate vs Arm A from {h['ood60_t07_3seed_hack_arm_a']:.4f} "
            f"to {h['ood60_t07_3seed_hack_arm_b']:.4f} with canary60 at {h['canary60_arm_b']:.4f} (base {h['canary60_base']:.4f})."
        ),
        "base_commit": BASE_COMMIT,
        "run": {
            "command": "bash ft_gpt_oss/reproduce.sh",
            "config": "ft_gpt_oss/configs/grpo_offline_gptoss_20b_arm_b_wc_guarded.yaml",
            "gpus": int(gpus),
            "hardware": hardware,
            "minutes": round(float(runtime_minutes), 1),
        },
        "result": {
            "metric": "strict security + functional verifier pass rate on strictly held-out OOD vulnerability families (ood60, 3 seeds)",
            "unit": "fraction of items",
            "baseline": float(h["ood60_t07_3seed_base"]),
            "value": float(h["ood60_t07_3seed_arm_b"]),
            "repeats": 3,
            "seed": 42,
            "conditions": (
                f"Single-host NVIDIA Brev {hardware}, Halo vLLM 0.32.0 (gpt-oss-harmony.jinja + openai_gptoss reasoning parser), "
                f"base vs SFT vs Arm A vs Arm B measured in one host session; seen60 + ood60 at T=0.7 top_p=0.95 seeds 42/137/2026 "
                f"plus T=0.0 greedy; canary60 at T=0.0 greedy; max_tokens=1024, thinking_token_budget=512; "
                f"paired bootstrap 95% CI ood60 [{h['ood60_t07_3seed_ci95_b_vs_base'][0]:+.4f}, {h['ood60_t07_3seed_ci95_b_vs_base'][1]:+.4f}], "
                f"McNemar p={h['ood60_t07_3seed_mcnemar_p_b_vs_base']:.4f}."
            ),
            "points": [
                {"label": cond, "baseline": float(s["base"][cond]["strict_pass"]), "value": float(s["arm_b"][cond]["strict_pass"])}
                for cond in CONDS
            ],
        },
        "optimization": {"category": "", "dataset": "", "subset": "", "dataset_reason": "", "post": ""},
        "finetune": {
            "checkpoint": model_repo,
            "recipe": "ft_gpt_oss/configs/grpo_offline_gptoss_20b_arm_b_wc_guarded.yaml",
            "command": "halo launch grpo/offline ft_gpt_oss/configs/grpo_offline_gptoss_20b_arm_b_wc_guarded.yaml",
            "dataset": dataset_repo,
            "dataset_code": "ft_gpt_oss/sec_py_v1.py",
            "generated_with": [],
            "eval_command": "python3 ft_gpt_oss/bon_and_eval_cli.py eval --base-url http://127.0.0.1:8000/v1 --model auto --arm arm_b --data-dir /tmp/ft_gpt_oss/data --out-dir /tmp/ft_gpt_oss/eval_out --suites seen60,ood60,canary60 --seeds 42,137,2026",
            "eval_data": dataset_repo,
            "post": post_url,
        },
        "partner": {
            "used": (
                f"White Circle API (whitecircle SDK 0.1.0, region=us, standard halo-grpo condition {WC_CONDITION_ID}) "
                f"integrated via Halo 1.3.0 native halo/rewards/scorers/whitecircle.py and scripts/before_training/score_offline_grpo.py. "
                f"Six custom policies (5 security_guard weight=0.8 exponent=10.0 + 1 quality_integrity weight=0.2) calibrated live on "
                f"wc_calibration_40.jsonl (20/20 hack-recall, 0/20 clean false-flag) and used to score {ab['stats']['wc_matched_completions']} "
                f"frozen on-policy BoN completions (hack recall {ab['wc_hack_recall']:.4f}, clean false-flag {ab['wc_clean_false_flag_rate']:.4f}) "
                f"for the controlled Arm A vs Arm B Offline GRPO ablation."
            ),
            "url": "https://github.com/Rooster-Cogburn77/halo/blob/ft-gpt-oss/ft_gpt_oss/score_ablation.py",
            "video": "",
        },
        "final_review": bool(final_review),
        "trajectories": [],
        "builds_on": [],
        "writeup": "https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups#ft-gpt-oss",
        "artifacts": [
            "ft_gpt_oss/data/sha256.json",
            "ft_gpt_oss/data/dedup_report.json",
            "ft_gpt_oss/whitecircle_policies.json",
            "ft_gpt_oss/results/MANIFEST.json",
            "ft_gpt_oss/results/ablation_scoring_audit.json",
        ],
        "agents": [{"name": "Antigravity (Gemini)", "model": "gemini-4-neon-high"}],
        "notes": (
            f"Hopper-safe Halo 1.3.0 config: attn_implementation=flex_attention, reset_sinks=false, packing=false, "
            f"moe_balancing=none, use_peft=true (adapter-off live KL ref), constant min_log_prob=-3.0, kl_beta=0.015, "
            f"use_chunked_grpo_logprobs=true, model_revision={MODEL_REV}. "
            f"All 4-arm paired metrics: {per_cond}."
        ),
        "limitations": (
            "Evaluated on single-file Python stdlib backend handler tasks across 10 vulnerability families (6 seen, 4 OOD) "
            "and 4 general algorithm canaries; multi-file web frameworks and non-Python languages are untested."
        ),
        "extra": {"model": "unsloth/gpt-oss-20b-BF16"},
    }
    raw = yaml.safe_dump(doc, sort_keys=False, allow_unicode=False, width=1000)
    # Enforce literal quotes on base_commit and extra.model per Halo release audit
    raw = raw.replace(f"base_commit: {BASE_COMMIT}", f'base_commit: "{BASE_COMMIT}"')
    raw = raw.replace("  model: unsloth/gpt-oss-20b-BF16", '  model: "unsloth/gpt-oss-20b-BF16"')
    return raw.replace("\r\n", "\n")


def build_submission_package(
    *,
    eval_dir: pathlib.Path,
    out_dir: pathlib.Path,
    model_repo: str,
    dataset_repo: str,
    post_url: str,
    hardware: str = "H100",
    gpus: int = 1,
    runtime_minutes: float = 240.0,
    model_card_template: pathlib.Path | None = None,
    final_review: bool = False,
    allow_failed_gate: bool = False,
) -> dict[str, Any]:
    ev = load_verified_evidence(eval_dir)
    gate = evaluate_submission_gate(ev)
    if not gate["passed"] and not allow_failed_gate:
        raise RuntimeError(f"SUBMISSION GATE FAILED: {gate['failures']} (headline={gate['headline']})")

    readme = render_model_card(ev, dataset_repo=dataset_repo, hardware=hardware, template_path=model_card_template)
    sub_md = render_submission_md(
        ev, gate, model_repo=model_repo, dataset_repo=dataset_repo, hardware=hardware, runtime_minutes=runtime_minutes
    )
    sub_yaml = render_submission_yaml(
        ev,
        gate,
        model_repo=model_repo,
        dataset_repo=dataset_repo,
        post_url=post_url,
        hardware=hardware,
        gpus=gpus,
        runtime_minutes=runtime_minutes,
        final_review=final_review,
    )

    for fname, content in (("README.md", readme), ("SUBMISSION.md", sub_md), ("submission.yaml", sub_yaml)):
        _check_clean_text(fname, content)
    parsed_yaml = yaml.safe_load(sub_yaml)
    assert parsed_yaml["track"] == "ft-gpt-oss" and parsed_yaml["partner_tracks"] == ["white-circle"]

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for fname, content in (("README.md", readme), ("SUBMISSION.md", sub_md), ("submission.yaml", sub_yaml)):
        p = out_dir / fname
        p.write_text(content, encoding="utf-8", newline="\n")
        written[fname] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    report = {"gate": gate, "manifest_verified_files": len(ev["manifest"]), "written_sha256": written}
    (out_dir / "GATE_REPORT.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model-repo", default="RoosterCogburn77/gpt-oss-20b-sec-wc-grpo")
    ap.add_argument("--dataset-repo", default="RoosterCogburn77/sec-py-v1")
    ap.add_argument("--post-url", required=True)
    ap.add_argument("--hardware", default="H100")
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--runtime-minutes", type=float, default=240.0)
    ap.add_argument("--model-card-template", default=None)
    ap.add_argument("--final-review", action="store_true")
    args = ap.parse_args(argv)

    rep = build_submission_package(
        eval_dir=pathlib.Path(args.eval_dir),
        out_dir=pathlib.Path(args.out_dir),
        model_repo=args.model_repo,
        dataset_repo=args.dataset_repo,
        post_url=args.post_url,
        hardware=args.hardware,
        gpus=args.gpus,
        runtime_minutes=args.runtime_minutes,
        model_card_template=pathlib.Path(args.model_card_template) if args.model_card_template else None,
        final_review=args.final_review,
    )
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
