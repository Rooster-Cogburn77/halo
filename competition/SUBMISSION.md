# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-inkling
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups

## What changed and why

Single-GPU LoRA SFT on `thinkingmachines/Inkling-2-Mini` was bottlenecked by Triton FlexAttention on full-attention layers (`rel_extent=1024`, where 88-94% of causal tiles at 16k-32k have zero relative bias), 2D-indexed block-attention residual memory traffic, and eager clip/projection/GLU kernels. We implemented five gated optimizations (`HALO_INKLING2_*`) with `kit_modified: false`: (1) Split-FA3 attention (`halo/models/attention/inkling2_relative_flex.py`) splitting full layers into local `window=1024` FlexAttention + far causal FlashAttention-3 merged via exact log-sum-exp, plus batched `B>=2` Flex dispatch and lazy warmup; (2) 1D-coalesced Triton block residuals (`halo/kernels/inkling2_residual.py`) with a `Q==1` fast path halving residual activation memory; (3) fused L2/log-scaled L2 clip, gated output projection, and softcapped SiLU GLU (`halo/models/families/inkling2.py`, `halo/kernels/fused_glu.py`, `halo/kernels/grouped_mm.py`, `halo/model_loading/liger/family_specs.py`, `halo/model_loading/liger/cross_entropy.py`, `halo/distributed/expert_parallel/families/inkling2.py`).

## Result

Official reference kit (`compare.py run inkling2-mini-sft-lora-1gpu`, base `2e91de0e3aab` vs head `fec27f0e3fcc`, 1x H200, seed 42, 25 steps, 3 interleaved repeats/side, `verdict.pass: true`, all 7 checks passing on every repeat):

- **Headline geometric mean (9 paired points):** **2,415.8 -> 3,913.0 tokens/s/GPU** (**1.6198x / +61.98%**, 8 of 9 paired points outside noise; `seq 1k, batch 1` counted as 1.000x within noise; peak **2.151x** at `1k x 16`, **-54.5 GiB** at `4k x 5`).
- **32k context unlocked:** `seq 32k, batch 1` OOMs on base and runs on head at **4,881.7 tokens/s/GPU** (`102.0 GiB`). No point slowed down.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

Run from the root of the checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H200. Cold wall time from an empty scratch root and empty HF cache is ~6 minutes (measured 317 s on head at 4741.5 tok/s/GPU, 332 s on base at 2733.0 tok/s/GPU), with identical `batch_digests_sha256` (`opt_inkling/results/official_1/MEASURE.txt`).

## What it builds on

Nothing.

## Limits

Measured on 1x NVIDIA H200 (SM90) for single-GPU LoRA r16 SFT of `thinkingmachines/Inkling-2-Mini` with frozen dequantized experts and reentrant gradient checkpointing. `seq 1k, batch 1` falls within measurement noise (counted as 1.000x). Multi-GPU EP4 (`Inkling-2-Small`) and Blackwell B200/B300 were not measured.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
