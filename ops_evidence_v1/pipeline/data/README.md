---
license: apache-2.0
pretty_name: ops_evidence_v1
tags:
  - halo-competition
  - incident-triage
  - synthetic
---

# ops-evidence-v1 — evidence-disciplined ops incident triage (White Circle Halo Competition)

*License: Apache-2.0, as required for materials separable from Halo by the Competition Terms §6.2(b) (read 2026-12-02).*

Dataset for the `ft-hf` submission **ops_evidence_v1** to the [White Circle Halo Competition](https://whitecircle.com/halo/competition), December 2026. Base model `Qwen/Qwen3-4B-Instruct-2507`, trained with Halo 1.3.0. Code (generator, eval harness, configs): the `ops_evidence_v1/` directory of the team's competition repository.

**Every item is procedurally generated; no LLM was used to generate any target (`generated_with: []`). No private data: synthetic Linux/Docker/service evidence bundles with fictional hosts and services, plus 30 real but sanitized WSL Ubuntu process/socket captures (no usernames, no private addresses).**

## The task

Given an evidence bundle and an operator question — which may contain a wrong premise or lack the decisive telemetry — the model answers with an `analysis_first` JSON object (`analysis`, `cited_evidence` 1–4 `E##` line ids, `premise_assessment`, `verdict`, `fault_code`) followed by `\boxed{VERDICT|FAULT_CODE|PREMISE_ASSESSMENT}`. Six cells: {fault present, no fault} × {premise correct, premise wrong, evidence missing}.

## Files

| file | rows | role |
|---|---|---|
| `sft_train.jsonl` | 1,200 | SFT targets (`messages`; assistant = `analysis_first` JSON + boxed triple) |
| `sft_val.jsonl` | 120 | SFT validation |
| `grpo_train.jsonl` | 600 | online-GRPO prompts (original set) |
| `grpo_train_v2.jsonl` | 600 | online-GRPO prompts, harder ID-only set (double-decoy bundles, style mix) |
| `grpo_train_v3.jsonl` | 600 | online-GRPO prompts weighted to the two `premise_wrong` cells (51.7 %) |
| `eval_id_120.jsonl` | 120 | held-out eval, in-distribution faults/services/entities |
| `eval_ood_120.jsonl` | 120 | held-out eval, **disjoint** faults (INODE_EXHAUSTION, OOM_KILLED_CGROUP, DNS_RESOLVE_SERVFAIL, UPSTREAM_BAD_GATEWAY), services and hosts |
| `eval_real_wsl_30.jsonl` | 30 | real WSL Ubuntu captures, zero generator overlap |
| `eval_counterfactual_40pairs.jsonl` | 80 | 40 minimal one-line flip pairs (line-delete / premise-invert / service-swap) |
| `eval_perturbed_60.jsonl` | 60 | unseen noise + PagerDuty/Slack framing + shuffled lines |
| `eval_canary_100.jsonl` | 100 | non-ops instruction-following canary (ops-schema bleed detector) |
| `wc_calibration_50.jsonl`, `wc_calibration_v2_30.jsonl` | 50, 30 | judge-calibration items |
| `dedup_report.json` | — | cross-split duplicate / overlap audit |
| `sha256.json` | — | sha256, bytes and row count of every file above |

## Integrity

`sha256.json` is the published hash list. The judge-facing eval (`eval_model_cli.py --data-url … --data-sha256 …/sha256.json`) fetches these files anonymously and refuses to score if any hash or row count differs.

## Disjointness

Training sets are in-distribution only: no held-out (OOD) fault, service or host appears in any training prompt, and no eval prompt or evidence bundle appears in any training set — verified by exact prompt match and by bundle-as-substring match (`dedup_report.json`; `grpo_v3_audit.json` in the repository). Judges test on fresh items.

## License

Data: Apache-2.0 (proposed by the team; the trained model follows the base model's license).
