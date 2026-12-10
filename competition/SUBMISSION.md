# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-26B-A4B-it
- Best-use tracks: lovable
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: ft-gemma

## What changed and why

Fine-tuned `google/gemma-4-26B-A4B-it` with LoRA SFT (r=64, alpha=128) on the lane's `calendar_exact_v1`
`sft_train` (1200 rows), for 110 optimizer steps (2 epochs x 55 packed steps at `max_length=2048`) with a cosine LR
and a 6-step warmup, `reasoning_effort_field=reasoning_effort`. Trained on HF Jobs 1x H200; evaluated same-server
base vs adapter on `eval_seen`, `eval_ood` and `eval_canary` with a paired item-bootstrap 95% CI and an exact
two-sided McNemar test. The adapter beats the base on every split, and the held-out OOD win is +50.00 pp. The gain
is structured reasoning-budget compression under the 2048-token budget — the base truncates before it answers, the
adapter answers within budget — not a broad reasoning improvement.

## Result

Headline (held-out `eval_ood`, exact-answer pass rate at `max_tokens=2048`): baseline 0.0375 (3.75%) -> value
0.5375 (53.75%), +50.00 pp. Conditions: one H200, `google/gemma-4-26B-A4B-it`, `max_tokens=2048`,
`reasoning_effort=medium`, seeds 42/137/2026 at T=0.7 plus greedy T=0.0, 3 repeats, seed 42; same-server paired
base vs adapter, `http_errors=0`. Measured points (baseline -> adapter):

- eval_seen (all configs) 0.125 -> 0.75625; greedy 0.1 -> 0.765; sampled 0.13333333333333333 -> 0.7533333333333333
- eval_ood (all configs) 0.0375 -> 0.5375; greedy 0.01 -> 0.555; sampled 0.04666666666666667 -> 0.5316666666666666
- eval_canary (all configs) 0.8375 -> 0.975; greedy 0.6833333333333333 -> 0.9833333333333333; sampled 0.8888888888888888 -> 0.9722222222222222

Every split's gain is significant under the exact McNemar test; the paired bootstrap 95% CI excludes zero.

## How to reproduce

```bash
bash ft_gemma/jobs/eval_judge_public.sh
```

One H200, measured on H200. The command serves the pinned base and the adapter as one vLLM LoRA module and runs the
paired eval on `eval_seen`, `eval_ood` and `eval_canary` with the lane's exact sha256-pinned verifier.

## What it builds on

Nothing — the task, verifier and data generator are the lane's own (sha256-pinned); no external corpus, no personal
data.

## Limits

The gain is reasoning-budget compression under `max_tokens=2048`, not general capability: the base is already
96.15-100% accurate on rows it does not truncate (eval_seen 100/104, eval_ood 30/30, eval_canary 201/201), and
fine-tuning mainly stops it truncating before the answer (OOD thought-cap truncation 96.25% -> 1.88%). The hardest
held-out family `epoch_conv` remains 0.0250. The adapter's own non-truncated conditional accuracy on eval_ood
(430/785 = 0.5478) is below the base's (30/30). One seed set (42/137/2026) plus greedy, one H200,
`calendar_exact_v1` only.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-10
