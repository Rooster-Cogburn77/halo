# Submission
<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): qwen3-4b-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: opt-hf-cpu
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups

## What changed and why

Halo's offline bake always ran a second sharded pass after tokenizing to drop rejection rows, whether or not the split held any. That pass made the map workers re-read the whole tokenized corpus, turn every id and mask entry into a Python object, and write another copy of the corpus to the cache. `has_rejected_rows` (`halo/data/pipeline/rejected_rows.py`) reads the split's Arrow columns instead: it answers False only when every `input_ids` is a non-empty list and every present `attention_mask` is a non-empty list with a non-zero entry, which is exactly what `is_valid_example` keeps. Anything else (a null, an empty list, a zero, a column that is not an integer list) runs the filter unchanged. `_drop_rejected_rows` (`halo/data/preprocessed/tokenization.py`) returns the map's own table when nothing can be rejected, so the outputs are the same by construction, and the kit's `batch_digests` agree on both rows.

## Result

Reference kit, base commit `2e91de0e3aab` against the submitted commit, on one H200-class node with 16 pinned CPUs. The row is CPU only: no GPU is used, there is no sequence length, batch size or seed, and each side ran 3 times after one discarded warm-up launch.

- `qwen3-4b-tokenization-cpu16`, whole sample: **3,545,056.7 → 4,042,775.7 text-tokens/s**, gain 1.1404 (+14.04%), outside noise (margin 9.4%). Checks on every repeat: inputs, batch_digests, cold_launches, whole_launch.
- The same change on `qwen3-4b-data-processing-cpu16` (the data-processing category, recorded in the manifest's notes): 3,272.0 → 3,734.4 rows/s, gain 1.1413 (+14.13%), outside noise, batch_digests ok.

No point slowed down.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

Run from the root of the checkout inside the public Halo image. It needs no GPU, and takes about 2 minutes from an empty scratch root and HF cache (the model download and the data build included). Run it on the base commit and on this commit, each with its own `--root`: the last line of both starts with `REFERENCE_RESULT` and holds the same `batch_digests_sha256`.

## What it builds on

Nothing.

## Limits

CPU-side only: the removed pass costs CPU time and disk writes that scale with corpus size and the number of map workers, so a small corpus gains little. A split that does hold rejected rows takes the unchanged filter. Measured on one node type on the kit's 100,000-row FineWeb-Edu sample with Qwen3-4B-Instruct-2507's tokenizer; other tokenizers, corpus sizes and worker counts were not measured. A first measurement on a local Docker VM (about 4.7 effective cores) read +23% on both rows; the real host gives the numbers above.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
