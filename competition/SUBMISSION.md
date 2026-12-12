# Wave-6 submission: opt-nemotron

- Track: opt-nemotron
- Public branch: opt-nemotron
- Team lead: @Rooster-Cogburn77

## Result

| row | base | Wave-6 | gain |
|---|---:|---:|---:|
| nemotron-3.5-lightning-data-processing-cpu16 | 1311.0 | 22446.7 | 17.1217x |

- HF job: `6b1d8d3d83f78225c4a1a8ce`
- Cold MEASURE.txt: not run in 1260s cap; cold_launches check passed
- All 4 checks passed on the promoted row(s): inputs, batch_digests, cold_launches, whole_launch.
- Companion row absent: the job was clipped during Row 2; primary-only promotion is explicit.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-12

## Limits

- Official cpu-xl artifacts only; numbers derived from result.json + MEASURE.txt.
