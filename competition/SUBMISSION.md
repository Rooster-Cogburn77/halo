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

Unified multi-dialect C11 ByteLevel BPE (Tekken + Qwen3) and parallel C11 BFD packing (`halo/data/pipeline/native_text_ops.py`, `text_batch.py`, `bfd_packing.py`, `coordinated_map.py`, `rejected_rows.py`, `tokenization.py`, `loading.py`) accelerate `Qwen/Qwen3-4B-Instruct-2507` CPU16 preparation bit-for-bit (Qwen3 ByteLevel BPE (151,643 vocab, 151,387 merges, ignore_merges=false, normalizer=NFC, per-thread 4,096-slot piece cache)). Compiled lazily once per process inside an unlinked `TemporaryDirectory` with zero hardcoded tables and automatic fallback.

## Result

Official HF Jobs H200 reference kit (`16` pinned CPUs, `base 2e91de0e3aab` vs `head cfb6068a9181`, `3` interleaved repeats after `1` warm-up per side, `100,000` FineWeb-Edu rows, `kit_modified: false`):

- **`qwen3-4b-tokenization-cpu16`** (primary): **`3705073.2` -> `16400761.9 text-tokens/s`**, gain **`4.4266`** (**`+342.66%`**), clock `28.069` -> `6.341 s`. All checks passed on every repeat.
- **`qwen3-4b-data-processing-cpu16`** (companion): **`3404.5` -> `12845.2 rows/s`**, gain **`3.7730`** (**`+277.30%`**), clock `29.373` -> `7.785 s`. All checks passed on every repeat.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an idle host with at least `16` CPUs. Cold empty-cache run takes about `2` minutes (`94 s` head / `121 s` base, identical digest `ad71cb432b21c683527c215f20412e6955248e7f7cf0c1723f3eb524f0438446`; companion `104 s` / `130 s`, identical digest `67589e2129ce273b4c4fe5f8ac9929d8f921432493d29c87711ccf27cf3023ee`).

## What it builds on

Nothing.

## Limits

CPU-side only. C11 fast path requires Linux with gcc in PATH and exact Tekken or Qwen3 ByteLevel BPE tokenizer.json structure (falling back automatically to multi-threaded HF and Arrow Python BFD otherwise). Supplementary-plane (>= U+10000), added-token, and NFC-unsafe (when normalizer=NFC) rows fall back to multi-threaded HF; single-process local parquet fast-load requires RAM proportional to the local file. Measured on one H200-class HF Jobs host (16 pinned CPUs) on the 100,000-row FineWeb-Edu sample.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
