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

Unified multi-dialect C11 ByteLevel BPE (Tekken + Qwen3) and parallel C11 BFD packing (`halo/data/pipeline/native_text_ops.py`, `text_batch.py`, `bfd_packing.py`, `coordinated_map.py`, `rejected_rows.py`, `tokenization.py`, `loading.py`) accelerate `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` CPU16 preparation bit-for-bit (Tekken ByteLevel BPE (131,072 vocab, 269,443 merges, ignore_merges=true, normalizer=None)). Compiled lazily once per process inside an unlinked `TemporaryDirectory` with zero hardcoded tables and automatic fallback.

## Result

Official HF Jobs H200 reference kit (`16` pinned CPUs, `base 2e91de0e3aab` vs `head 8baedb5a4def`, `3` interleaved repeats after `1` warm-up per side, `100,000` FineWeb-Edu rows, `kit_modified: false`):

- **`nemotron-3.5-lightning-data-processing-cpu16`** (primary): **`3913.1` -> `13732.5 rows/s`**, gain **`3.5093`** (**`+250.93%`**), clock `25.555` -> `7.282 s`. All checks passed on every repeat.
- **`nemotron-3.5-lightning-tokenization-cpu16`** (companion): **`4223560.0` -> `17191311.0 text-tokens/s`**, gain **`4.0703`** (**`+307.03%`**), clock `24.776` -> `6.087 s`. All checks passed on every repeat.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on an idle host with at least `16` CPUs. Cold empty-cache run takes about `2` minutes (`65 s` head / `82 s` base, identical digest `1886f67c7816a4b2c59c0b9a4d8ec9d408d0d742ffee60a6d7a32db85728d055`; companion `63 s` / `82 s`, identical digest `e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5`).

## What it builds on

Nothing.

## Limits

CPU-side only. C11 fast path requires Linux with gcc in PATH and exact Tekken or Qwen3 ByteLevel BPE tokenizer.json structure (falling back automatically to multi-threaded HF and Arrow Python BFD otherwise). Supplementary-plane (>= U+10000), added-token, and NFC-unsafe (when normalizer=NFC) rows fall back to multi-threaded HF; single-process local parquet fast-load requires RAM proportional to the local file. Measured on one H200-class HF Jobs host (16 pinned CPUs) on the 100,000-row FineWeb-Edu sample.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
