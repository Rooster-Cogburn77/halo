# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-mistral
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups#opt-mistral

## What changed and why

Wave-5 C11 Ultra stack (register-only pure-ASCII Tekken/Qwen3 pre-tokenizers, 64-byte aligned PieceCacheSlot with 8-byte fast_piece_hash and ntoks==1 inline push, AVX2 memset merge table init, byte-balanced 16-thread partitioning and parallel bpe_assemble_flat, two-phase zero-copy parallel C11 BFD packing, direct C11 tokenizer.json parsing with static zlib+base64 BMP table and background-overlapped -O3 -march=native compile, lazy C11 fast-tokenizer proxy, and fingerprint-free single-process local Parquet load). Bit-exact with stock HF tokenization and TRL BFD packing; automatic fallback whenever any gate differs.

## Result

Official HF Jobs `cpu-xl` reference kit (`16` pinned CPUs, job `6b1cb44083f78225c49f9f15`, `base 2e91de0e3aab` vs `head d8dd602af785`, `3` interleaved repeats after `1` warm-up per side, `kit_modified: false`):

- **`mistral-small-4-data-processing-cpu16`** (primary): **`1486.2` -> `12405.4 rows/s`**, gain **`8.3472`** (**`+734.72%`**), clock `67.287` -> `8.061 s`, launch `98.0` -> `39.8 s`, CPU `645.3` -> `21.9 s` (`29.5x` less CPU).
- **`mistral-small-4-tokenization-cpu16`** (companion): **`1646776.5` -> `11366745.1 text-tokens/s`**, gain **`6.9024`** (**`+590.24%`**), clock `63.543` -> `9.206 s`, launch `95.8` -> `40.7 s`, CPU `638.7` -> `20.8 s` (`30.7x` less CPU).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an idle host with at least `16` CPUs, cold empty-cache.

## What it builds on

Nothing.

## Limits

CPU-side only. The C11 Tekken fast path requires Linux with gcc in PATH and exact Tekken ByteLevel BPE tokenizer.json structure (falling back automatically to multi-threaded HF and Arrow Python BFD for other tokenizers, non-Linux platforms, missing gcc, or >2 GiB chunked Arrow arrays). Supplementary-plane (>= U+10000) and added-token-bearing rows fall back to multi-threaded HF; single-process parquet fast-load requires RAM proportional to the local file. Measured on one H200-class host (16 pinned CPUs) on the 100,000-row FineWeb-Edu sample with Mistral Small 4's tokenizer; other tokenizers, corpus sizes, and worker counts were not measured.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-11
