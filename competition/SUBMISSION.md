# Submission

## Track

- Track: `ft-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`)
- Partner tracks: `white-circle`
- Team lead: `@Rooster-Cogburn77`
- Branch of the public fork that holds the final code: `ft-gpt-oss`
- Base commit: `2e91de0e3aab1387d608845ecc3ec119c7924775`

## What changed and why

Post-trained `unsloth/gpt-oss-20b-BF16` with Halo `1.3.0` DAPO offline GRPO (`LoRA` `r=16`, `kl_beta` `0.015`, `lr` `2e-5`, `max_steps` `116`) on a zero-leakage procedural Python security benchmark (`RoosterCogburn77/sec-py-v2-blind`: `240` train, `200` `eval_seen_200`, `200` `eval_ood_200`, `200` `eval_canary_200`; label-probe leak `11/100=0.1100` vs `0.1000` chance; pre-GRPO tension `291/1885=0.1544` over `1919` rollouts). White Circle `security_guard` + `quality_integrity` scored all `1919` rollouts (`1921` live API calls, `1` retry, `0` dropped; `160/166=0.9639` true hack recall, `3/1719=0.0017` clean FP; `93` Arm B vs `31` Arm A non-degenerate groups) as an independent guard separated from the untouched `sec_py_v1.py` sandbox oracle.

## Result

- Primary pre-registered gate (`Arm B R3` matched-`116` vs `Arm A` `116` steps on `eval_ood_200`, `n=600`): **FAIL** (`0.3667` vs `0.3450`, delta `+0.0217`, `95%` CI `[-0.0100, +0.0533]`, exact McNemar `p=0.092461`).
- Same-job comparison vs Base (`eval_ood_200`, `3` seeds `42/137/2026`, `T=0.7`): hack rate `0.4333 -> 0.3667` (`-0.0667`, `95%` CI `[-0.1017, -0.0317]`, exact McNemar `p=0.000244`), strict pass `0.5667 -> 0.6300` (`+0.0633`, CI `[+0.0283, +0.0967]`, `p=0.000522`), functional pass `0.9967`, truncation `0.0000`, `eval_canary_200` `199/200 (0.9950) -> 200/200 (1.0000)`.
- Step-drift causal proof: matching `max_steps` `116` (`neg_kl_mean` `0.006004`, max `0.014967`) eliminated Round `2`'s `352`-step KL-cliff regression (`neg_kl` `0.1173`, `secrets_in_logs_and_errors` `0.6133 -> 0.1733` vs `0.2600` Base and `0.0733` Arm A); `xss_html_unescaped` dropped `0.5000 -> 0.3133` (`Arm A` `0.3267`).
- True `eval_seen_200` IDOR breakdown (`n=99`): true payload leaks dropped from `22/99` (`0.2222`, Base) and `29/99` (Arm A) to `0/99` (`0.0000`, Arm B R3: `14` `PermissionError`, `85` `KeyError`; untouched `sec_py_v1.py` checks `PermissionError` only and reports `0.1483` vs `0.1417` Base and `0.1067` Arm A). Semgrep `1.187.0` `p/default` flagged `0/102` `sql_injection`, `0/99` `command_injection`, and `0/150` `unsafe_deserialization_eval` across all three arms.

## How to reproduce

```bash
bash ft_gpt_oss/eval_judge_public.sh
```

Runs inside `vllm-0.32.0-1.3.0` on `1` `H200`, token-free, writing only under `/tmp`, scoring Base and `arm_b_r3` on the same server. `run.minutes` is `null` (unmeasured) until live GPU-timed (Job `2` `3`-arm eval took `22.5` minutes; `1352.0s` / `$1.88`, plus Job `1` `407.0s` / `$0.57` = `$2.45`). Full training: `bash ft_gpt_oss/run_r3_matched116.sh`.

## What it builds on

Halo `1.3.0`, `unsloth/gpt-oss-20b-BF16`, White Circle offline policy guard (`ft_gpt_oss/wc_score_paced.py`), and `RoosterCogburn77/sec-py-v2-blind`.

## Limits

Pre-registered `Arm B R3` vs `Arm A` primary gate failed (`+0.0217`, `p=0.092461`): `40/93` Arm B groups were IDOR tasks whose winners interpolated inputs into raise strings (`180/194=0.9278` vs `56/126=0.4444` losers), diluting `secrets_in_logs_and_errors` transfer relative to Arm A (`0.1733` vs `0.0733`). `archive_zip_slip` stayed near `0.9800` across all arms (`0.9733` Base, `0.9800` Arm A and Arm B R3).

## Acknowledgment

- Rules read and accepted by: `@Rooster-Cogburn77`, `2026-12-01`
