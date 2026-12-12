# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): nemotron-3.5-lightning-data-processing-cpu16
- Best-use tracks: none
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-nemotron
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups#opt-nemotron

## What changed and why

Wave-5 C11 Ultra stack (register-only pure-ASCII Tekken/Qwen3 pre-tokenizers, 64-byte aligned PieceCacheSlot with 8-byte fast_piece_hash and ntoks==1 inline push, AVX2 memset merge table init, byte-balanced 16-thread partitioning and parallel bpe_assemble_flat, two-phase zero-copy parallel C11 BFD packing, direct C11 tokenizer.json parsing with static zlib+base64 BMP table and background-overlapped -O3 -march=native compile, lazy C11 fast-tokenizer proxy, and fingerprint-free single-process local Parquet load). Bit-exact with stock HF tokenization and TRL BFD packing; automatic fallback whenever any gate differs.

## Result

Official HF Jobs `cpu-xl` reference kit (`16` pinned CPUs, job `6b1cb3a3cc12545d6563f0cd`, `base 2e91de0e3aab` vs `head 4f3d066c54d4`, `3` interleaved repeats after `1` warm-up per side, `kit_modified: false`):

- **`nemotron-3.5-lightning-data-processing-cpu16`** (primary): **`1435.3` -> `17815.8 rows/s`**, gain **`12.4124`** (**`+1141.24%`**), clock `69.671` -> `5.613 s`, launch `101.2` -> `36.5 s`, CPU `678.0` -> `19.8 s` (`34.2x` less CPU).
- **`nemotron-3.5-lightning-tokenization-cpu16`** (companion): **`1676314.6` -> `18812628.5 text-tokens/s`**, gain **`11.2226`** (**`+1022.26%`**), clock `62.423` -> `5.562 s`, launch `94.5` -> `36.7 s`, CPU `666.6` -> `19.6 s` (`34.1x` less CPU).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an idle host with at least `16` CPUs, cold empty-cache.

## What it builds on

Nothing.

## Limits

CPU-side only. C11 fast path requires Linux with gcc in PATH and exact Tekken or Qwen3 ByteLevel BPE tokenizer.json structure (falling back automatically to multi-threaded HF and Arrow Python BFD otherwise). Supplementary-plane (>= U+10000), added-token, and NFC-unsafe (when normalizer=NFC) rows fall back to multi-threaded HF; single-process local parquet fast-load requires RAM proportional to the local file. Measured on one H200-class HF Jobs host (16 pinned CPUs) on the 100,000-row FineWeb-Edu sample.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-11
