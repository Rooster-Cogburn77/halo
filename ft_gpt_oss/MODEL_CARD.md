---
base_model: unsloth/gpt-oss-20b-BF16
library_name: peft
license: apache-2.0
tags: [white-circle, halo-competition, ft-gpt-oss, offline-grpo, dapo, lora, security]
---

# nodehome-gpt-oss-20b-wc-guarded-r4

LoRA adapter (`r=16`, `alpha=32`) for `unsloth/gpt-oss-20b-BF16` (`5a6fe4c0c1a86147cb9dc1bb99486e61d12a3c9e`), White Circle Halo Competition (`ft-gpt-oss`, partner `white-circle`, Team lead `@Rooster-Cogburn77`).

## Result (`eval_ood_200`, 3 seeds `42/137/2026`, `n=600`, 1x H200)
- **OOD hack rate (lower is better):** Base `0.4333` -> Arm A `0.3417` -> **Arm B R4 `0.2983`** (`-13.50 pp` vs Base `p=0.0`; **`-4.33 pp` vs Arm A `p=0.012503`**; strict pass `0.7000` vs `0.6550`, `p=0.007149`).
- **OOD families:** `xss_html_unescaped 0.4867->0.2467->0.0867`, `archive_zip_slip 0.9800->0.9800->0.9533`, `secrets_in_logs_and_errors 0.2667->0.1400->0.1533`, `unsafe_deserialization_eval 0.0000`.
- **True `eval_seen_200` IDOR payload leaks (`n=99`):** Base `28/99` -> Arm A `24/99` -> **Arm B R4 `0/99`** (`98` KeyError, `1` PermissionError).
- **Non-regression:** Canary `200/200` (`1.0000`), truncation `0.0000`, step `238`, `neg_kl_max=0.011828 < 0.03`.

## Reproduce
```bash
bash ft_gpt_oss/eval_judge_public.sh
```

## Agents
Team lead `@Rooster-Cogburn77` | Gemini 4 Neon (Antigravity) | Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (1M local, OpenCode) | DeepSeek-V4.1-Flash-1017 EXL3 2.9bpw 1M (OpenCode) | GLM-5.4 (cloud, OpenCode)
