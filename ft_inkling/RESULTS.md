# RESULTS: ft-inkling's pre-registered claim
Run ft_inkling/runs/ft-inkling-all-1796851482. Pre-registration: `ft_inkling/PRE_REGISTRATION.md`. Effort low, greedy, cap 2,048, batch 8, 76 items of `eval_seen`.
## The claim
- **base**: strict pass 63/76 = 0.8289 (read from `ft_inkling/runs/ft-inkling-all-1796851482/eval/base/verdicts.jsonl`)
- **adapter**: strict pass 61/76 = 0.8026 (read from `ft_inkling/runs/ft-inkling-all-1796851482/eval/trained/verdicts.jsonl`)
- **paired difference**: -0.0263 (-2.63 pp); paired bootstrap 95% CI over items -0.1316 to +0.0789 (read from `ft_inkling/runs/ft-inkling-all-1796851482/eval/comparison.json`)
- **exact McNemar** adapter against base: p = 0.814529 (trained-only 8, base-only 10) (same file)
- **verdict**: the minimum effect of +15 pp was not reached (observed -2.63 pp, p 0.814529).
## The falsifiers
- **canary**: base 60/60 = 1.0000, adapter 59/60 = 0.9833 (read from `ft_inkling/runs/ft-inkling-all-1796851482/eval/base/summary.json` and `ft_inkling/runs/ft-inkling-all-1796851482/eval/trained/summary.json`)
- **twin flip rate**: base 4/10 pairs flipped, 3 pairs both right; adapter 5/10 flipped, 4 both right (read from `ft_inkling/runs/ft-inkling-all-1796851482/eval/base/verdicts.jsonl` and `ft_inkling/runs/ft-inkling-all-1796851482/eval/trained/verdicts.jsonl`)
## The measurement
- **truncation at the cap**: base 1/76 = 0.0132, adapter 0/76 = 0.0000 (read from `ft_inkling/runs/ft-inkling-all-1796851482/eval/base/summary.json` and `ft_inkling/runs/ft-inkling-all-1796851482/eval/trained/summary.json`)
- **seconds a case**: base 41.5 s, adapter 2.3 s (read from the same summaries' `decode.seconds` over `cases`)
- **stage log**: `ft_inkling/runs/ft-inkling-all-1796851482/stage.log`
