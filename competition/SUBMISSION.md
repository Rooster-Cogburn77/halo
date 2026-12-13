# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: none (`partner_tracks: []`)
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Round 3 thinking-preserving LoRA SFT of `thinkingmachines/Inkling-2-Mini` on `policy-adjudicate-v1`
`sft_train_r3` (1,800 distinct rows), 204 packed optimizer steps, cosine LR 1e-4,
`eos_token: "<|end_message|>"`. Trained on one NVIDIA Brev 1x H100 in `hopper-1.3.0`, job
`ft-inkling-r3-1797023476`: 5,463.5 s, $5.71 against a $6.58 cap. Certified adapter SHA-256
`80bbaa791695b0bbda50c6debe5380ab0f25fc9b4ff7bececf58d4be0bfd8cb5`.

The causal ablation is the point: same task and schedule family, changing target span and hard-family
coverage.
- Run 1 (reply-only targets): 0.8026 on eval_seen, no thinking.
- Run 2A (trace targets masked by the image): 0.4474.
- Run 2B (Winner E, 600 rows, trace targets trained): 0.9342.
- Round 3 (Winner E, 1,800 rows, hard families): 0.9737 on eval_seen,
1.0 on eval_ood, 0.9125 on the full 80-item
counterfactual (40 twin pairs).

## Result

Headline (`eval_seen`, 76 items, strict pass rate, greedy at effort low): baseline 0.8421 -> 0.9737 (+0.1316), exact McNemar trained-only 11
/ base-only 1, p = 0.006348, 95% paired bootstrap CI [0.0526, 0.2237].
3-seed sampled eval_seen (42,137,2026): 0.8465 -> 0.9737 (+0.1272), McNemar p = 0.001953, CI [0.0614, 0.2018].
Full 80-item counterfactual (40 twin pairs) greedy: 0.65 -> 0.9125 (+0.2625), p = 1.9e-05; both-right 34/40.
Measured points (baseline -> adapter):

- eval_seen (76) 0.8421 -> 0.9737
- eval_ood (45) 0.8444 -> 1.0
- counterfactual (80) 0.65 -> 0.9125
- canary (60) 1.0 -> 1.0
- eval_seen 3-seed (76x3) 0.8465 -> 0.9737
- eval_ood 3-seed (45x3) 0.8444 -> 1.0
- counterfactual 3-seed (80x3) 0.6708 -> 0.9167
- Run 1 reply-only SFT (76) 0.8421 -> 0.8026
- Run 2A masked-thinking SFT (76) 0.8421 -> 0.4474
- Run 2B Winner-E SFT (76) 0.8421 -> 0.9342
- Round 3 Winner-E SFT (76) 0.8421 -> 0.9737

Thinking gate: `thinking_chars_median` 449 (gate >= 100); 0/1044 trained replies truncated (rate 0.0).

## How to reproduce

```bash
bash ft_inkling/eval_judge_public.sh
```

One H100 inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; the full 3-seed + cf80 paired
certification ran on Colab NVIDIA RTX PRO 6000 Blackwell 96 GB (transformers 5.24.1). The adapter is
read anonymously from the Hub, no token.

## Platforms used

NVIDIA Brev 1x H100 (Round-3 SFT; job `ft-inkling-r3-1797023476`, 5,463.5 s, $5.71), Google Colab Pro+
NVIDIA RTX PRO 6000 Blackwell 96 GB (full paired 3-seed + cf80 eval), Halo `hopper-1.3.0`, Hugging Face
Hub. No partner platform track is claimed; $0 personal spend (the $5.71 Brev training job used free NVIDIA Brev competition credits).

## What it builds on

`thinkingmachines/Inkling-2-Mini` (Thinking Machines), Halo `hopper-1.3.0`, NVIDIA Brev, Google Colab.
The task, verifier, generator and splits are this lane's own.

## Limits

One task schema; greedy + 3 sampling seeds [42,137,2026]; the paired eval ran on Colab RTX PRO 6000
Blackwell 96 GB, not the training H100; Winner E puts `<|end_message|>` in the eos set, so rows end at
the segment closer and the `<|content_model_end_sampling|>` stop gets no loss.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-12
