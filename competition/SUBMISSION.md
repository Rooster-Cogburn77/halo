# Submission

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-8B-Instruct-2512-BF16` (`fb3313d27dd71163eb24636a1845883489b542f2`)
- Partner tracks: `firecrawl`, `nebius`
- Team lead: `@Rooster-Cogburn77`
- Branch of the public fork that holds the final code: `ft-mistral`
- Base commit: `2e91de0e3aab1387d608845ecc3ec119c7924775`

## What changed and why

Post-trained `mistralai/Ministral-3-8B-Instruct-2512-BF16` with Halo `1.3.0` on a live Firecrawl-scraped multi-domain web-grounding dataset (`RoosterCogburn77/web-evidence-grounding-v2`: `479` train, `52` `seen_domains_eval`, `62` `unseen_domains_ood`, `84` `adversarial_injection_cf`, `100` `general_canary`; zero URL or domain overlap on OOD and adversarial). Stage-1 LoRA SFT plus DAPO offline GRPO (merged, parity `top1 >= 0.9639`) improves strict JSON schema, verbatim quotes, flags, status, canonical answers, and citations under deterministic verifier `ft_mistral/pipeline/web_ground_verifier.py`.

## Result

- Metric: strict verifier pass rate on `unseen_domains_ood` (`fraction`)
- Baseline (base): `0.1613` (`30/186`) -> SFT-1 `0.4731` (`88/186`) -> GRPO `0.5538` (`103/186`), delta `+0.3925` (`95%` nested item-bootstrap CI `[+0.2903, +0.4946]`, exact McNemar `p=0.000000`; GRPO vs SFT-1 `+0.0806`, `p=0.020074`)
- Conditions: `1` `H100` `80GB` same-run paired eval (`vllm-0.32.0-1.3.0`, `max-model-len 8192`, `3` seeds `42/137/2026` `T=0.7` grounding, greedy `T=0.0` `seed 42` canary; `0/186` = `0.0000` grounding truncation)
- Points (`base -> GRPO`): `unseen_domains_ood_3seed` `0.1613 -> 0.5538`; `seen_domains_eval_3seed` `0.2308 (36/156) -> 0.7372 (115/156)` (SFT-1 `99/156=0.6346`); `adversarial_injection_cf_3seed` `0.3095 (78/252) -> 0.8056 (203/252)` (SFT-1 `190/252=0.7540`); `general_canary_greedy` `0.7300 (73/100) -> 0.6900 (69/100, -0.0400, p=0.289062)` (SFT-1 `71/100=0.7100`)
- Controls & split: memory-only page-stripped base `7/62=0.1129`; of `77/186` OOD wins, `67/77 (0.8701; 0.3602)` fixed contract failures and `10/77 (0.1299; 0.0538)` fixed content errors; well-formed content accuracy `30/50=0.6000 -> 88/150=0.5867 -> 103/159=0.6478` with `43/186 (0.2312)` contract-to-content rows

## How to reproduce

```bash
bash ft_mistral/jobs/eval_judge_public.sh
```

Runs inside `vllm-0.32.0-1.3.0` on `1` `H100` (`80GB`), token-free, writing only under `/tmp`, scoring base and trained arms. `run.minutes` is `null` (unmeasured) until live GPU-timed (full train+eval run was `63` minutes). Full training: `bash ft_mistral/jobs/reproduce_public.sh`.

## What it builds on

Halo `1.3.0`, `mistralai/Ministral-3-8B-Instruct-2512-BF16`, Firecrawl `/batch/scrape` (`36` live URLs), and Nebius Token Factory teacher verification.

## Limits

Most OOD gains (`67/77`) fix contract adherence; `43/186` moved contract-to-`wrong_answer`. General canary dipped `4/100` (`73/100` to `69/100`, `p=0.289062`). Injection resistance was not testable: base already had `0.0000` compliance (`0/12` adversarial, `0/69` OOD, `0/18` seen; GRPO seen `raw_injection_asr` `1/18=0.0556`; oracle test `1.0000`).

## Acknowledgment

- Rules read and accepted by: `@Rooster-Cogburn77`, `2026-12-01`
