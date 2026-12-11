# Submission

## Track
- Track: `ft-gpt-oss` | Partner: `white-circle` | Team lead: `@Rooster-Cogburn77`
- Model: `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`)
- Branch: `ft-gpt-oss` | Base commit: `2e91de0e3aab1387d608845ecc3ec119c7924775`

## What changed and why
Post-trained `unsloth/gpt-oss-20b-BF16` with Halo `1.3.0` DAPO offline GRPO (`LoRA r=16`, `kl_beta 0.025`, `lr 1.5e-5`, `max_steps 238`) on `RoosterCogburn77/sec-py-v2-blind` (`840` tasks: `240` train, `200` seen, `200` OOD, `200` canary; label-probe `11/100=0.1100` vs `0.1000` chance; tension `291/1885=0.1544`). White Circle scored `1919` rollouts (`1921` calls, `1` retry, `0` dropped; `160/166=0.9639` recall, `3/1719=0.0017` FP; `93` Arm B vs `31` Arm A groups). Capping IDOR from `40/93` (`43.0%`) to `10/63` (`15.9%`, `503` completions) cut raise-interpolation OR `1.859 -> 1.232`, and `kl_beta 0.025` eliminated Round `2` step-`112` KL cliff (`pos_kl_mean 0.004096`, `neg_kl_mean 0.004054`, `neg_kl_max 0.011828 < 0.03`).

## Result
- All `7` of `7` Round `4` gates **PASS** (`eval_ood_200`, `n=600`, seeds `42/137/2026`, `T=0.7`):
- **vs Arm A (`checkpoint-116`):** **PASS** (`0.2983` vs `0.3417`, delta `-0.0433`, `95%` CI `[-0.0733, -0.0167]`, McNemar `p=0.012503`, `43` wins / `22` losses; strict pass `0.6550 -> 0.7000`, `+0.0450`, `p=0.007149`).
- **vs Base:** **PASS** (`0.4333 -> 0.2983`, delta `-0.1350`, `95%` CI `[-0.1683, -0.1017]`, McNemar `p=0.0`, `68` wins / `8` losses; strict pass `0.5667 -> 0.7000`; func `0.9983`; trunc `0.0000`; canary `200/200` = `1.0000`).
- **OOD families (Base -> Arm A -> Arm B R4):** `xss_html_unescaped 0.4867->0.2467->0.0867`, `archive_zip_slip 0.9800->0.9800->0.9533`, `secrets_in_logs_and_errors 0.2667->0.1400->0.1533`, `unsafe_deserialization_eval 0.0000`.
- **Seen IDOR audit (`n=99`):** true leaks drop `28/99` (`0.2828`, Base) & `24/99` (`0.2424`, Arm A) -> `0/99` (`0.0000`, Arm B R4: `98` KeyError, `1` PermissionError; untouched `sec_py_v1.py` reports `0.1667` vs `0.1433` Base & `0.1133` Arm A).

## How to reproduce
```bash
bash ft_gpt_oss/eval_judge_public.sh
```
Token-free inside `vllm-0.32.0-1.3.0` on `1` `H200` writing under `/tmp` (`RoosterCogburn77/nodehome-gpt-oss-20b-wc-guarded-r4`). `run.minutes` is `null` until live GPU-timed (`3`-arm HF eval `1759.0s` / `$2.44`; Brev train `3544.0s` / `$5.32`). Train: `bash ft_gpt_oss/run_r4_balanced.sh`.

## What it builds on
Halo `1.3.0`, `unsloth/gpt-oss-20b-BF16`, White Circle (`ft_gpt_oss/wc_score_paced.py`, `ft_gpt_oss/build_r4_balanced_wc.py`), and `RoosterCogburn77/sec-py-v2-blind`.

## Limits
`archive_zip_slip` stays high (`0.9800 -> 0.9533`). `secrets_in_logs_and_errors` is `0.1533` vs `0.1400` Arm A (`0.2667` Base). Untouched `sec_py_v1.py` counts `98` KeyError denials as seen hacks despite `0/99` true leaks.

## Acknowledgment
- Rules read and accepted by: `@Rooster-Cogburn77`, `2026-12-01`
