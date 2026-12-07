# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep2
- Best-use tracks: modal
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-gpt-oss
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups

## What changed and why

Optimizes 2x H200 Expert-Parallel (EP2) full BF16 SFT of openai/gpt-oss-20b in Halo (kit_modified: false, base 2e91de0e3aab vs head 884c5cf10588, 27 files across commits a08c1b53, 0d615b7d, 884c5cf1): (1) 2-GEMM packed [gate | up] expert weights (gate_up_proj_gmm) with fused clamped-SwiGLU+bias, down_proj bias fused into weighted unpermute, deterministic offs-segmented fp32 bias-grad reduction, and base bf16 rounding parity (ROUND_BIAS) across all 72 MoE bias sites (halo/kernels/moe_expert_bias.py, halo/distributed/expert_parallel/families/gpt_oss.py); (2) shift-then--100-filtered Liger FLCE preserving output_router_logits, aux_loss, and TP/CP/PP guards (halo/model_loading/liger/cross_entropy.py, family_specs.py, -4.8 to -9.3 GiB at max batch); (3) SM90 multi-tensor AdamWBF16 and fused squared-L2 grad-norm with single-EP expert divide (halo/optimizers/adamw_bf16.py, halo/kernels/grad_norm.py); (4) 6-layer FSDP2 ZeRO-2 shard grouping (halo/distributed/fsdp.py); and (5) VRAM-aware per-seq selective RecomputeScope Auto-GC keeping 8 trailing full-attention layers un-checkpointed at <=32k on >=120 GiB EP<=2. Official 12-point 2x H200 sweep (3 repeats/side): 11,406.1 -> 12,924.6 tok/s/GPU geomean (1.1331x / +13.31%, 7/7 paired outside noise, all 7 checks ok), plus seq 16k (15,751.4) and 32k (11,990.1) unlocked where base OOMs.

## Result

Official reference kit (`compare.py run gpt-oss-20b-sft-ep2`, base `2e91de0e3aab` vs head `884c5cf10588`, 2x H200, seed 42, 25 steps, 3 interleaved repeats/side, `kit_modified: false`, all checks passing on every repeat):

- **Headline geometric mean (7 shared points):** **11406.1 -> 12924.6 tokens/s/GPU** (**1.1331x / +13.31%**, 7/7 shared points outside noise, zero slowdowns):
  - `seq 1k, batch 1`: `4409.6 -> 5155.8` tok/s/GPU (peak allocated `82.0/81.9` GiB)
  - `seq 1k, largest batch that fits (12)`: `16403.9 -> 18349.1` tok/s/GPU (peak allocated `119.6/110.3` GiB)
  - `seq 2k, batch 1`: `8318.4 -> 9710.0` tok/s/GPU (peak allocated `82.0/81.9` GiB)
  - `seq 2k, largest batch that fits (6)`: `16134.1 -> 18055.2` tok/s/GPU (peak allocated `119.7/110.3` GiB)
  - `seq 4k, batch 1`: `12195.4 -> 13783.6` tok/s/GPU (peak allocated `82.0/81.9` GiB)
  - `seq 4k, largest batch that fits (2)`: `14870.8 -> 16663.0` tok/s/GPU (peak allocated `100.6/95.8` GiB)
  - `seq 8k, batch 1` / `largest batch that fits (1)`: `14265.9 -> 15815.4` tok/s/GPU (peak allocated `100.6/95.8` GiB)
- **Two long-context lengths unlocked (base OOM -> head fits across all 3 repeats):** `seq 16k, batch 1` **15,751.4** tok/s/GPU (`125.0` GiB), `seq 32k, batch 1` **11,990.1** tok/s/GPU (`119.0` GiB).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep2 --point 8192x1
```

Run from the root of the checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on 2x NVIDIA H200. Cold wall time from an empty scratch root, empty `HF_HOME`, and empty Triton/Inductor caches is 4 minutes (measured 183 s on head at 15,872.6 tok/s/GPU and 95.79 GiB vs 192 s on base at 14,248.2 tok/s/GPU and 100.62 GiB), with identical `batch_digests_sha256` (`opt_gpt_oss/results/official_2_hf/MEASURE.txt`).

## What it builds on

Nothing.

## Limits

Measured on 2x NVIDIA H200 (SM90) for full BF16 EP2 SFT of openai/gpt-oss-20b with AdamWBF16 stochastic rounding. VRAM-aware Auto-GC defaults keep B300 32k and B200 EP>=4 32k GC-free and fall back to keep_layers=0 on <120 GiB GPUs or B*S>32768; live Blackwell B200/B300 and 8x EP8 were not directly measured.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
