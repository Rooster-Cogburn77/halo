# Wave-6 submission: opt-mistral

- Track: opt-mistral
- Public branch: opt-mistral
- Team lead: @Rooster-Cogburn77

## Result

| row | base | Wave-6 | gain |
|---|---:|---:|---:|
| mistral-small-4-data-processing-cpu16 | 1503.3 | 20048.1 | 13.3364x |

- HF job: `6b1da10283f78225c4a1bae5`
- Cold MEASURE.txt wall: `89` s
- All 4 checks passed on the promoted row(s): inputs, batch_digests, cold_launches, whole_launch.
- Companion row absent: primary-only promotion run intentionally (--primary-only); companion row not scheduled.
- Best-use tracks: modal
- Partner evidence: Modal Sandboxes validation (opt_mistral_cpu/run_modal_opt_mistral.py, 1,421 s + 1,223 s, $5.06 competition Modal credits, $0 personal spend)

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-12

## Limits

- Official cpu-xl artifacts only; numbers derived from result.json + MEASURE.txt.
