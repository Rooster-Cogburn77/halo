# Wave-6 submission: opt-hf

- Track: opt-hf
- Public branch: opt-hf-cpu
- Team lead: @Rooster-Cogburn77

## Result

| row | base | Wave-6 | gain |
|---|---:|---:|---:|
| qwen3-4b-tokenization-cpu16 | 1435227.6 | 24298131.8 | 16.9298x |

- HF job: `6b1d87f783f78225c4a1a361`
- Cold MEASURE.txt: not run in 1260s cap; cold_launches check passed
- All 4 checks passed on the promoted row(s): inputs, batch_digests, cold_launches, whole_launch.
- Companion row absent: the job was clipped during Row 2; primary-only promotion is explicit.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-12

## Limits

- Official cpu-xl artifacts only; numbers derived from result.json + MEASURE.txt.
