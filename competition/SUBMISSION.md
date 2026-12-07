# Submission
<!-- One page at most; keep in step with competition/submission.yaml. -->

## Track

- Track: ft-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): none (post-training track)
- Reference row (optimization tracks): none
- Best-use tracks: openrouter
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: ft-nemotron

## What changed and why

`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (revision `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) was post-trained with Halo 1.3.0 on `nemotron_code_patch_v3` across 6 seen families and 3 strictly unseen families (`lru_ttl_cache`, `expr_planner`, `lease_queue`). Under 8192 tokens, Base collapses into thinking loops (`98.15%` trunc seen, `75.93%` unseen). Stage-1 LoRA SFT on 547 execution-verified OpenRouter traces (`openai/gpt-oss-120b` via `teacher_trace_gen.py` over 630 disjoint prompts: 360 base `train_sft1` + 270 `build_sft_train_v4.py` additions) lifted `fresh_seen` (`0.0046 -> 0.1713`, `p = 2.84e-10`) but stalled on strictly unseen families (`0.1574 -> 0.1944`, `+0.0370`, `p = 0.5413`), dipped on MIT HumanEvalFix (`0.9434 -> 0.9245`), and truncated `34.26%` to `34.72%`. Two rounds of strict binary `{0.0, 1.0}` DAPO Offline GRPO (`min_log_prob -3.0`, `kl_beta 0.015`, `lr 1.5e-5`, GA 16; Round-1 163 groups / 1203 completions; Round-2 187 groups / 1278 completions; Epoch-1 `checkpoint-76` from 2-epoch cosine schedule locked on disjoint `dev_seen` `0.3796` vs `0.3519`) cured loop collapse and beat both Base and SFT-1 across seen and strictly unseen families while improving MIT HumanEvalFix at 3.3x shorter reasoning.

## Result

- Headline (`fresh_unseen`): **0.1574 -> 0.4167** (`+0.2593`, 95% CI `[+0.1204, +0.3981]`, 34/6, exact McNemar `p = 0.000008`; strict isolated execution verifier pass rate, unit: fraction of rollouts).
- Pure GRPO lift over SFT-1: **`+0.2222`** on `fresh_unseen` (`0.1944 -> 0.4167`, `p = 0.000536`) and **`+0.1065`** on `fresh_seen` (`0.1713 -> 0.2778`, `p = 0.003202`).
- Conditions: ONE HF Jobs 1x H200 paired job (`6b16e707d4e4160c761b24f6`, `6507.0 s` / `108.5 min`, `$9.04`, Halo `vllm-0.32.0-1.3.0`, 0 HTTP errors across 2040 rollouts; T=0.7 seeds 42/137/2026 on `fresh_seen` 72x3=216 and `fresh_unseen` 36x3=108; greedy 0.0 seed 42 on 159 MIT `ood_humanevalfix` items). Repeats: 3. Seed: 42. Truncation: `75.93% -> 0.93%` unseen, `98.15% -> 1.85%` seen, `3.77% -> 1.26%` OOD. Median tokens: `8192 -> 1863` unseen, `8192 -> 2651` seen, `1859 -> 564` OOD.

- `fresh_unseen_t07_3seed_vs_base`: 0.1574 -> 0.4167
- `fresh_seen_t07_3seed_vs_base`: 0.0046 -> 0.2778
- `ood_humanevalfix_159_greedy_vs_base`: 0.9434 -> 0.9497
- `fresh_unseen_t07_3seed_vs_sft1`: 0.1944 -> 0.4167
- `fresh_seen_t07_3seed_vs_sft1`: 0.1713 -> 0.2778
- `ood_humanevalfix_159_greedy_vs_sft1`: 0.9245 -> 0.9497
- `fresh_unseen_t07_3seed_vs_base_think_off`: 0.1019 -> 0.4167
- `fresh_seen_t07_3seed_vs_base_think_off`: 0.0093 -> 0.2778
- `ood_humanevalfix_159_greedy_vs_base_think_off`: 0.8553 -> 0.9497
- `fresh_unseen_seed42_ep1_8k_vs_base_16k`: 0.3889 -> 0.4722
- `fresh_seen_seed42_ep1_8k_vs_base_16k`: 0.2361 -> 0.25

## How to reproduce

```bash
bash ft_nemotron/jobs/eval_public.sh RoosterCogburn77/nodehome-nemotron-3.5-lightning-code-patch-r2-ep1 /tmp/eval_out/champion
```

Requires 1 H200 GPU inside `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (~25 minutes/model across all 3 suites; zero tokens; writes outside the repository tree under `/tmp/eval_out`). Pass `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` for Base. Full 3-stage training (`RoosterCogburn77/nodehome-nemotron-code-patch-v3`) is in `bash ft_nemotron/jobs/reproduce_public.sh`.

## What it builds on

Nothing.

## Limits

- Where `base_think_16k` finishes within 16384 tokens (30/72 seen, 22/36 unseen), its conditional `non_truncated_pass_rate` is `0.5667` / `0.6364` while truncating `58.33%` / `38.89%`; GRPO's core gain is disciplined budget-bounded reasoning (`6.2x` to `7.3x` shorter CoT curing 8192 loop collapse) plus significant lift over SFT-1.
- `frame_codec` (`0.0556` vs `sft1` `0.1389`), `rate_circuit` (`0.1111`), and `lease_queue` (`0.3611` vs base `0.3889`) remain hard-tail limits (`151/216` `exec:test_failed` seen, `56/108` + `7` `exec:import_error` unseen).

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
