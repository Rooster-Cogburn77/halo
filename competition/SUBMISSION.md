# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep2
- Best-use tracks: modal
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-gemma
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups

## What changed and why

Full BF16 EP2 SFT of `google/gemma-4-26B-A4B-it` on 2x NVIDIA H200 was bottlenecked by full 262k-vocab logits materialization (OOMing at 8k and above), mem-efficient SDPA on `head_dim=512` global layers past the matmul budget, 627 per-tensor SM90 `AdamWBF16` launches per step, eager rotary and causal-mask copies, bf16 atomic router-scale backward, and all-or-nothing activation checkpointing. We implemented gated, zero-kit-edit (`kit_modified: false`) optimizations across 25 files: (1) `Gemma4ForConditionalGeneration` Liger head registration + single-pass chunked softcap FLCE (`halo/model_loading/liger/{cross_entropy,family_specs,dispatch}.py`); (2) Split-D128 WGMMA Triton `WideFA` (`halo/kernels/wide_head_attention.py`), bit-exact in-place Triton causal-mask fill (`halo/kernels/causal_softmax.py`), and zero-copy Hopper FA3 sliding dispatch past 4096 tokens (`halo/models/attention/sdpa_flex_sliding.py`); (3) 0-ULP no-FMA SM90 Triton RoPE (`halo/kernels/gemma4_rope.py`), deterministic fp32 Triton router-scale backward (`halo/kernels/gemma4_router_scale.py`), and bit-exact sibling dense MLP / DeepEP side-stream overlap (`halo/distributed/expert_parallel/families/gemma4.py`); (4) SM90 multi-tensor `AdamWBF16` (`627 -> 3` launches/step), fused squared-L2 grad-norm with 0-ULP deferred power-of-two expert scaling and cached shard groups, and 10-layer FSDP2 ZeRO-2 grouping (`halo/optimizers/adamw_bf16.py`, `halo/kernels/grad_norm.py`, `halo/trainers/parallelism/{grad_clipping,grad_sync}.py`, `halo/distributed/fsdp.py`); and (5) VRAM-aware 3-tier selective `RecomputeScope` Auto-GC unlocking 8k, 16k, and 32k without regressing B200/B300.

## Result

Official reference kit (`compare.py run gemma4-26b-a4b-sft-ep2`, base `2e91de0e3aab` vs head `c7b259d3692b`, 2x H200, seed 42, 25 steps, 3 interleaved repeats/side, `kit_modified: false`, all checks passing on every repeat with `627/627` stepped parameters):

- **Headline geometric mean (5 shared points):** **5,808.8 -> 6,862.4 tokens/s/GPU** (**1.1814x / +18.14%**, 5/5 shared points outside noise, zero slowdowns):
  - `seq 1k, batch 1`: `2,881.3 -> 3,403.7` tok/s/GPU (peak allocated `101.9/101.6` GiB)
  - `seq 1k, largest batch that fits (5)`: `7,453.9 -> 8,592.4` tok/s/GPU (peak allocated `126.0/118.8` GiB)
  - `seq 2k, batch 1`: `5,279.2 -> 6,304.9` tok/s/GPU (peak allocated `101.9/102.0` GiB)
  - `seq 2k, largest batch that fits (2)`: `7,702.9 -> 9,158.5` tok/s/GPU (peak allocated `118.1/112.9` GiB)
  - `seq 4k, batch 1` / `largest batch that fits (1)`: `7,572.7 -> 9,011.7` tok/s/GPU (peak allocated `122.0/117.6` GiB)
- **Three long-context lengths unlocked (base OOM -> head fits across all 3 repeats):** `seq 8k, batch 1` **10,764.1** tok/s/GPU (`126.2` GiB), `seq 16k, batch 1` **9,072.4** tok/s/GPU (`112.6` GiB), `seq 32k, batch 1` **6,806.9** tok/s/GPU (`117.9` GiB).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep2 --point 4096x1
```

Run from the root of the checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 2x NVIDIA H200. Cold wall time from an empty scratch root, empty `HF_HOME`, and empty Triton/Inductor caches is 6 minutes (measured 358 s on head at 8,594.91 tok/s/GPU and 117.62 GiB, 349 s on base at 7,179.13 tok/s/GPU and 121.95 GiB), with identical `batch_digests_sha256` (`opt_gemma/results/official_1/MEASURE.txt`).

## What it builds on

Nothing.

## Limits

Measured on 2x NVIDIA H200 (SM90) for full BF16 EP2 SFT of `google/gemma-4-26B-A4B-it` with `AdamWBF16` stochastic rounding. VRAM-aware Auto-GC guards preserve GC-free execution on B300 `16384x1` and B200 `<=8192`, though live Blackwell B200/B300 and 8x EP8 hardware were not directly measured. Sliding layers at `<=4096` keep compiled FlexAttention rather than FA3 to preserve Gemma 4's Step-2 stochastic-rounding loss-band margin.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
