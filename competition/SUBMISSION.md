# Submission

## Track

- Track: `ft-inkling`
- Model: thinkingmachines/Inkling-2-Mini
- Best-use tracks: none (`partner_tracks: []`)
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: ft-inkling

## What changed and why

Round 4 thinking-preserving LoRA SFT of `thinkingmachines/Inkling-2-Mini`, built deterministically by
`build_r4_thinking_sft.py` (2,400 distinct verifier-passing cases) and trained with
`sft_lora_r4_thinking.yaml`. It targets Round 3's remaining misses with a policy-order
unchecked-rule trace and compound-rule facts/missing precision, then is certified against the banked
live Colab Round-3 base and trained arms.

The causal ablation is the point (eval_seen, Brev H100 baseline 0.8289 = 63/76):
- Run 1 (reply-only targets): 0.8026.
- Run 2A (trace masked by image): 0.4474.
- Run 2B (Winner E, 600 rows): 0.9342.
- Round 3 (Winner E, 1,800 rows, cf20): 0.9737 (live).
- Round 4 (Winner E, 2,400 rows, cf80 + 3-seed): 0.9868.

## Result

Headline (`eval_seen`, 76 items, greedy at effort low): 0.9868; `eval_ood` 1.0; `canary` 1.0.
R4-vs-Base and R4-vs-R3 paired deltas, exact McNemar p and 10k bootstrap 95% CIs are recomputed from
verdicts.jsonl in cert_report_r4.json (zero hand-typed scores).

## How to reproduce

```bash
bash ft_inkling/eval_judge_public.sh
```

One GPU inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`; the adapter is read anonymously, no
token. Rows: `python3 build_r4_thinking_sft.py`; train: `python scripts/training/sft.py
sft_lora_r4_thinking.yaml`.

## Platforms used

NVIDIA Brev / training GPU for the Round-4 SFT, Google Colab Pro+ NVIDIA RTX PRO 6000 Blackwell 96 GB
for the full paired 3-seed + cf80 eval, Halo `hopper-1.3.0`, Hugging Face Hub. No partner platform
track is claimed; $0 personal spend (Round-4 Brev job ft-inkling-r4-1797139221, 4,296.5 s on scaleway_H100, $4.73 free NVIDIA Brev competition credits; $10.44 combined R3+R4).

## What it builds on

`thinkingmachines/Inkling-2-Mini` (Thinking Machines), Halo `hopper-1.3.0`, the certified Round-3
adapter, and the banked live Colab Round-3 base/trained verdicts.

## Limits

One task schema; greedy + 3 sampling seeds [42,137,2026]; paired eval on Colab RTX PRO 6000 Blackwell
96 GB; Winner E puts `<|end_message|>` in the eos set; thinking preserved beside the scored reply.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-12
