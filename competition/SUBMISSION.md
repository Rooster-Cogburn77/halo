# Submission
<!-- One page at most. Keep in step with competition/submission.yaml and state no number not in the manifest. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-mistral
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups

## What changed and why

Profiling stock `prepare_dataset.py` on Mistral Small 4's Tekken ByteLevel BPE tokenizer (`131,072` vocab, `269,443` merges, `1,000` added tokens) showed `tokenizers` regex pre-tokenization and per-row Python/HF IPC dominating CPU time alongside a second sharded filter pass and Python BFD packing. Six modules accelerate the pipeline bit-for-bit:

- `halo/data/pipeline/native_text_ops.py`: embeds a C11 Tekken ByteLevel BPE encoder and parallel C11 BFD packer compiled lazily once per process inside an unlinked `TemporaryDirectory` (zero persistent cache, zero repo artifacts, zero hardcoded tables), dynamically built from `backend_tokenizer.to_str()` after strict `tokenizer.json` structural gating.
- `halo/data/pipeline/text_batch.py` & `halo/data/preprocessed/tokenization.py`: pass Arrow string buffers directly into C11 with multi-threaded HF fallback for supplementary-plane and added-token rows, dropping empty rows inline to eliminate the second sharded filter pass.
- `halo/data/pipeline/bfd_packing.py`, `halo/data/pipeline/coordinated_map.py` & `halo/data/sources/loading.py`: pack scratch BFD batches in parallel C11 matching TRL `_pack_bfd` bit-for-bit and load single-file local parquet directly into Arrow memory on single-process runs.

## Result

Official reference kit on Modal (H200-class host, `16` pinned CPUs, `base 2e91de0e3aab` vs `head dcc806004653`, `3` interleaved repeats after `1` discarded warm-up per side, `100,000` FineWeb-Edu rows, `kit_modified: false`):

- **`mistral-small-4-data-processing-cpu16`** (primary `data-processing` row): **`3,619.5` -> `16,917.6 rows/s`**, gain **`4.6740`** (**`+367.40%`**, noise margin `4.03%`), clock `27.628` -> `5.911 s`, CPU `301.43` -> `13.00 s` (`23.2x` less CPU, CPU share `0.68` -> `0.14`). All checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches` (`0.99`), `whole_launch` (`21.7` / `20.7 s` saved).
- **`mistral-small-4-tokenization-cpu16`** (companion row in `notes` and `artifacts`): **`4,089,224.0` -> `21,040,447.1 text-tokens/s`**, gain **`5.1453`** (**`+414.53%`**, noise margin `3.85%`), clock `25.589` -> `4.973 s`, CPU `289.94` -> `11.71 s` (`24.8x` less CPU), all checks passed (`cold_launches` `1.04`, `whole_launch` `20.6` / `22.0 s` saved).

No point slowed down.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Run from the root of the checkout inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. Needs no GPU and finishes in about `2` minutes from an empty scratch root and HF cache (`113 s` head / `143 s` base on Modal, identical digest `d3ff5e013d17733f17fa`; companion tokenization row `111 s` / `142 s`, identical digest `e9d042ae40e72f0aa2ef`).

## What it builds on

Nothing.

## Limits

CPU-side only. The C11 fast path requires Linux with `gcc` in `PATH` and exact Tekken ByteLevel BPE `tokenizer.json` structure (falling back automatically to multi-threaded HF and Arrow Python BFD for other tokenizers, non-Linux hosts, missing `gcc`, or `>2 GiB` chunked Arrow columns). Supplementary-plane and added-token rows fall back to multi-threaded HF, and single-process parquet fast-load requires RAM proportional to the local file. Measured on one H200-class host (`16` pinned CPUs) on the `100,000`-row FineWeb-Edu sample with Mistral Small 4's tokenizer; local Docker VM read `8.06x` / `8.39x`, while the real host numbers are reported above.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
