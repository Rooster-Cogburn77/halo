# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-hf-cpu
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups#opt-hf

## What changed and why

Wave-5 C11 Ultra stack (register-only pure-ASCII Tekken/Qwen3 pre-tokenizers, 64-byte aligned PieceCacheSlot with 8-byte fast_piece_hash and ntoks==1 inline push, AVX2 memset merge table init, byte-balanced 16-thread partitioning and parallel bpe_assemble_flat, two-phase zero-copy parallel C11 BFD packing, direct C11 tokenizer.json parsing with static zlib+base64 BMP table and background-overlapped -O3 -march=native compile, lazy C11 fast-tokenizer proxy, and fingerprint-free single-process local Parquet load). Bit-exact with stock HF tokenization and TRL BFD packing; automatic fallback whenever any gate differs.

## Result

Official HF Jobs `cpu-xl` reference kit (`16` pinned CPUs, job `6b1cb3f3cc12545d6563f1c9`, `base 2e91de0e3aab` vs `head 087ca326f5ea`, `3` interleaved repeats after `1` warm-up per side, `kit_modified: false`):

- **`qwen3-4b-tokenization-cpu16`** (primary): **`1442750.9` -> `21864505.0 text-tokens/s`**, gain **`15.1547`** (**`+1415.47%`**), clock `72.083` -> `4.756 s`, launch `103.1` -> `35.1 s`, CPU `722.3` -> `21.9 s` (`32.9x` less CPU).
- **`qwen3-4b-data-processing-cpu16`** (companion): **`1327.5` -> `19459.0 rows/s`**, gain **`14.6583`** (**`+1365.83%`**), clock `75.329` -> `5.139 s`, launch `104.9` -> `35.1 s`, CPU `725.8` -> `22.2 s` (`32.7x` less CPU).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an idle host with at least `16` CPUs, cold empty-cache.

## What it builds on

Nothing.

## Limits

CPU-side only. C11 fast path requires Linux with gcc in PATH and exact Tekken or Qwen3 ByteLevel BPE tokenizer.json structure (falling back automatically to multi-threaded HF and Arrow Python BFD otherwise). Supplementary-plane (>= U+10000), added-token, and NFC-unsafe (when normalizer=NFC) rows fall back to multi-threaded HF; single-process local parquet fast-load requires RAM proportional to the local file. Measured on one H200-class HF Jobs host (16 pinned CPUs) on the 100,000-row FineWeb-Edu sample.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-11
