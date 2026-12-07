# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-meta
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups#opt-meta

## What changed and why

Muse Glimmer 30B LoRA SFT on one H200 spent its memory on the release's full logits plane, which runs out of memory at 32k tokens, and its time on eager centered RMSNorms, an eager SwiGLU and rotary in every layer, per-tensor optimizer launches, and checkpointing at every length. The head scores the loss a chunk of rows at a time (`halo/model_loading/liger/muse_glimmer_flce.py`), runs the centered RMSNorms through one `F.rms_norm` and the SwiGLU through Halo's fused combine, applies the rotary with a 0-ULP Triton kernel, adds AdamWBF16's tensors in one launch, and switches checkpointing off on as many trailing layers as the card's measured memory line leaves beside a 20 GiB reserve (`halo/models/families/muse_glimmer.py`). Each lever has its own toggle, documented in `agent-docs/reference/configuration-reference.md`.

## Result

Official reference kit (`compare.py run muse-glimmer-30b-sft-lora-1gpu`, base `2e91de0e` vs head `d3cbc5f9`, 1x H200, seed 42, 25 steps, 3 interleaved repeats per side, `kit_modified: false`, every check passing on every repeat):

- **Headline geometric mean (9 shared points):** **2377.6 -> 3504.9 tokens/s/GPU** (**1.4742x / +47.42%**, 9 of 9 shared points outside noise, zero slowdowns):
  - seq 1k, batch 1: `1826.2 -> 3753.1` tokens/s/GPU
  - seq 1k, largest batch that fits (16): `2569.1 -> 3313.0` tokens/s/GPU
  - seq 2k, batch 1: `2202.1 -> 4175.3` tokens/s/GPU
  - seq 2k, largest batch that fits (8): `2551.6 -> 3276.7` tokens/s/GPU
  - seq 4k, batch 1: `2403.3 -> 4317.5` tokens/s/GPU
  - seq 4k, largest batch that fits (5): `2532.2 -> 3207.8` tokens/s/GPU
  - seq 8k, batch 1: `2465.3 -> 3404.7` tokens/s/GPU
  - seq 8k, largest batch that fits (2): `2497.1 -> 3188.7` tokens/s/GPU
  - seq 16k, batch 1: `2458.3 -> 3120.6` tokens/s/GPU
  - seq 16k, largest batch that fits (1): `2458.3 -> 3120.6` tokens/s/GPU
- **1 point unlocked (the base runs out of memory; the head fits on all 3 repeats) at:** seq 32k, batch 1 2894.0 tokens/s/GPU (91.9 GiB).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

Run from the root of the checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 1x H200. Cold, from an empty scratch root, an empty `HF_HOME` and empty Triton and Inductor caches, the command takes 3 minutes a side: 159 s on the head at 4332.91 tokens/s/GPU and 128.78 GiB, 162 s on the base at 2409.28 tokens/s/GPU and 71.20 GiB, 1.7984x on the head, with identical `batch_digests_sha256` and `data_sha256` (`opt_meta/results/official_1/MEASURE.txt`).

## What it builds on

Nothing.

## Limits

Measured on 1x H200 only. The un-checkpointing budget's constants describe this model in bf16 with r64 LoRA and AdamWBF16; another model, precision or optimizer is guarded by the memory floor and the reserve but was not measured. The fused centered RMSNorm and SwiGLU are tolerance-class, not bit-exact. Every layer leaves checkpointing at 4,096 tokens and below on a measured fit that sits inside the reserve.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
