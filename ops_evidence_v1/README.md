# ops_evidence_v1: Evidence-Disciplined Ops Incident Triage on Qwen3-4B (Halo Competition)

Code, configs, and result artifacts for the `ft-hf` submission to the White Circle Halo Competition
(partner tracks: `modal`, `baseten`). Base model: `Qwen/Qwen3-4B-Instruct-2507`, post-trained with
Halo 1.3.0 on Hugging Face Jobs (H200). Halo `base_commit`: `37fee13fca39a47b7ee4d3b357ec468f66b514ff`.
Code in this directory is separate from Halo and is under Apache-2.0 (Competition Terms, Licensing).
Trained checkpoints follow the base model's license.

## Public Assets

- Model checkpoint: `RoosterCogburn77/qwen3-4b-ops-grpo-v3-ckpt25`
- Dataset: `RoosterCogburn77/ops-evidence-v1`
- Writeup: `https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups#ft-hf`
- Manifest and summary: `competition/submission.yaml`, `competition/SUBMISSION.md`

## What the Model Does

Given a Linux/Docker/service evidence bundle and an operator question (which may contain a wrong premise or
lack the decisive telemetry), the model answers with an `analysis_first` JSON object (`analysis`,
`cited_evidence` with 1 to 4 `E##` line IDs, `premise_assessment`, `verdict`, `fault_code`) followed by
`\boxed{VERDICT|FAULT_CODE|PREMISE_ASSESSMENT}`. The boxed triple lets Halo's stock `accuracy` and `format`
reward terms grade completions with no container changes. Six cells cover `{fault present, no fault} x
{premise correct, premise wrong, evidence missing}`. All data is procedurally generated (no private data,
no LLM in the loop).

## Layout

- `reproduce.sh`: one-command host reproduction driver (`--preflight` validates environment, configs, and
  hashes without launching; default run downloads the public hash-verified dataset into `$SCRATCH`, runs the
  18-step SFT warm start, then 25 steps of 2-GPU online Det-GRPO).
- `pipeline/build_ops_datasets.py`: procedural generator for the canonical SFT, GRPO, and eval splits plus
  deduplication report.
- `pipeline/build_grpo_v3.py`: builder for the submitted premise-wrong-weighted GRPO prompt set
  (`grpo_train_v3.jsonl`, 600 rows, 310 wrong-premise) with full cross-split dedup and tokenizer length checks.
- `pipeline/configs/`: submitted configs `sft_qwen3_4b_ops_light.yaml` (18-step SFT warm start ->
  `checkpoint-12`) and `grpo_qwen3_4b_ops_det_v3_test.yaml` (25-step online Det-GRPO -> `checkpoint-25`),
  alongside earlier ablation and exploration configs (`sft_qwen3_4b_ops.yaml`, `grpo_qwen3_4b_ops_det.yaml`,
  `grpo_qwen3_4b_ops_hybrid.yaml`, `grpo_qwen3_4b_ops_base_det.yaml`, `grpo_qwen3_4b_ops_det_smoke.yaml`,
  `whitecircle_policies.json`).
- `pipeline/eval_model_cli.py` and `pipeline/eval_ops.py`: standalone judge-facing HTTP evaluation CLI
  (stdlib only, anonymous dataset fetch with SHA-256 verification against `sha256.json`, paired item
  bootstrap 95% CIs, counterfactual pair analysis, and 100-item general canary; mocked unit tests live in
  `python3 ops_evidence_v1/pipeline/test_grpo_pipeline.py` and `python3 ops_evidence_v1/pipeline/eval_ops.py test`
  with `RoosterCogburn77/ops-evidence-v1` files placed in `ops_evidence_v1/pipeline/data/`).
- `pipeline/modal_eval_app.py`: Modal Sandbox evaluation runner (1x H200 on Halo's vLLM 0.32.0 image).
- `pipeline/baseten_judge_audit.py`: independent blind two-judge audit script for Baseten Model APIs
  (`DeepSeek-V4-Pro-0813` and `DeepSeek-V4.1-Flash`, `--analyze-only` reproduces aggregate tables offline).
- `pipeline/data/`: hash manifests (`sha256.json`, `sha256.txt`), `dedup_report.json`, `eval_canary_100.jsonl`,
  and judge calibration sets. Training and ops eval splits live in `RoosterCogburn77/ops-evidence-v1`.
- `pipeline/results/`:
  - `modal_H200_final_v3/`: frozen base vs submitted v3 evaluation (`MANIFEST.json`, `comparison_base_vs_v3.json`,
    per-suite summaries and rows).
  - `baseten_judge_audit/`: raw judge records, request hashes, `JUDGE_AUDIT.md`, and `PAIRWISE_DECOMPOSITION.json`.
  - `modal_deepen_control_1/`: out-of-distribution request-broadening negative control (`CONTROL.md`, `MANIFEST.json`).
  - `modal_H200_1202_2024/`, `modal_H200_suites_b/`, `ckpt25_vs_base_h200/`, `light_vs_base_h200/`,
    `base_vs_sft_h200/`: three-arm comparison jobs, cross-provider H200 checks, and earlier SFT/v2 evaluations.
  - `grpo_v3v2_trainer_metrics.json`, `grpo_det-v3-test_server_6b108a1d.log`, `sft_light_v3_6b0fa697.log`:
    per-step trainer records and job logs (full trainer logs > 10 MB are excluded per repository size rules).
- `probe/`: early learnability probes and disposable WSL real-capture harness (`capture_real_wsl.py`).

## Reproduce

- **Training (from a clean checkout on a host with Docker and 2x Hopper/Blackwell GPUs):**
  ```bash
  bash ops_evidence_v1/reproduce.sh --preflight
  bash ops_evidence_v1/reproduce.sh
  ```
- **Evaluation (judge-facing, stdlib only, no token, writes outside the checkout):**
  Serve the checkpoint behind an OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`, then run:
  ```bash
  python3 ops_evidence_v1/pipeline/eval_model_cli.py --base-url http://127.0.0.1:8000/v1 --arm model=auto --data-url https://huggingface.co/datasets/RoosterCogburn77/ops-evidence-v1/resolve/main/ --data-sha256 https://huggingface.co/datasets/RoosterCogburn77/ops-evidence-v1/resolve/main/sha256.json --suites id120,ood120,real30,cf40,pert60,canary100 --top-k 20 --out-dir /tmp/eval_out
  ```
- **Offline verification of the blind two-judge audit (with `eval_*.jsonl` from `RoosterCogburn77/ops-evidence-v1` in `ops_evidence_v1/pipeline/data/`):**
  ```bash
  python3 ops_evidence_v1/pipeline/baseten_judge_audit.py --analyze-only
  ```

## Notes on Historical Artifacts

- `sft_h200_run1.log` + `base_vs_sft_h200/`: initial 72-step full SFT (lr 5e-6) memorized targets by one epoch
  (entropy 0.238 -> 0.0065) and left 95-99% degenerate GRPO groups at T=1.0, motivating the 18-step warm start
  (`sft_qwen3_4b_ops_light.yaml`, `checkpoint-12`).
- `pipeline/run_grpo_full.py`, `run_grpo_smoke.py`, `run_hf_jobs_eval.py`, `run_h200_eval.py`,
  `audit_grpo_smoke_deep.py`, `calibrate_wc_v2.py`, and the `probe/` scripts are retained for provenance from
  earlier HF Jobs and Colab L4 diagnostic runs; `reproduce.sh`, `eval_model_cli.py`, and `baseten_judge_audit.py`
  are the standalone submission entry points.
