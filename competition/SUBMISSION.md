# Submission

## Track

- Track: ft-meta
- Model: meta-models/Muse-Glimmer-30B
- Best-use tracks: none
- Team lead: @Rooster-Cogburn77
- Branch of the public fork that holds the final code: ft-meta
- Writeup: https://huggingface.co/spaces/RoosterCogburn77/halo-competition-writeups#ft-meta

## What changed and why

An adapter for Muse-Glimmer that writes one read-only SQL query for a question over a SQLite schema. It was trained with offline GRPO on completions the base model sampled from itself, and every completion was scored by executing it against the question's database and comparing the returned rows with the reference query's rows. No judge model is involved. The adapter ships as it is and is served over the base model with LoRA enabled. The evaluation suites and the training groups are published in a public dataset repository beside it.

## Result

- Metric: pass@1, execution-verified text-to-SQL on BIRD dev (a prediction passes when its SQLite result equals the gold query's) (fraction)
- Baseline, the base model: 0.444444
- With the change: 0.477778
- Measured 3 times a side, seed 42, on H200
- Conditions: three sampled seeds (42, 137, 2026) at temperature 0.7, top-p 0.95, top-k 20, an 8,192-token cap; vLLM 0.32.0 on one H200; the adapter served with --enable-lora --max-lora-rank 64 over meta-models/Muse-Glimmer-30B at revision 1297fd7dfeac4598948a5d15886968435c81c2b7; pinned chat template (sha256 d3b1ddb2ded6); points holds two runs: the lane's six, and a public rerun of the eval command, Hugging Face Jobs job 6b1892a66c8590431152ce2f
- Every point measured, baseline -> with the change:
  - BIRD dev, three seeds (42, 137, 2026): `0.444444 -> 0.477778` fraction
  - Spider ood_real probe, three seeds (42, 137, 2026): `0.813333 -> 0.866667` fraction
  - B4 v3 parametric, three seeds (42, 137, 2026): `0.99537 -> 1.0` fraction
  - BIRD dev, greedy: `0.416667 -> 0.483333` fraction
  - Spider ood_real probe, greedy: `0.82 -> 0.82` fraction
  - B4 v3 parametric, greedy: `0.986111 -> 0.986111` fraction
  - BIRD dev, three seeds (42, 137, 2026), public rerun of the eval command: `0.438889 -> 0.461111` fraction
  - Spider ood_real probe, three seeds (42, 137, 2026), public rerun of the eval command: `0.806667 -> 0.873333` fraction
  - B4 v3 parametric, three seeds (42, 137, 2026), public rerun of the eval command: `1.0 -> 0.99537` fraction
  - BIRD dev, greedy, public rerun of the eval command: `0.433333 -> 0.483333` fraction
  - Spider ood_real probe, greedy, public rerun of the eval command: `0.84 -> 0.88` fraction
  - B4 v3 parametric, greedy, public rerun of the eval command: `0.986111 -> 1.0` fraction

## How to reproduce

```bash
bash ft_meta/jobs/eval_public.sh --suites ood --mode both --out-dir /tmp/ft_meta_eval
```

Run from the root of the checkout; the command writes under /tmp, outside the checkout. A measured wall time for it, when there is one, is in the writeup. Judge-capped run: --suites ood --mode both runs in ~17-22 min on 1x H200 (within the 30-minute judge cap), staging and SHA-verifying OOD data, serving the base model with LoRA grpo_ep2, and scoring both arms.

## What it builds on

Nothing.

## Limits

The three evaluation suites are small (sixty, fifty and seventy-two items), so the paired bootstrap interval excludes zero on two of them and the exact McNemar test on one, the Spider ood_real probe; on BIRD dev it does not reach the conventional threshold. Greedy decoding was measured with a single seed. The adapter is served as it was trained, never merged: a bf16 merge cannot carry a delta this small relative to the weights, so the merged model is not the function that was evaluated. Each verdict comes from executing the query under an instruction-count budget in the serve image's SQLite, so another SQLite build can score a few heavy queries differently. Nothing was measured on other database engines, on multi-turn dialogue, or outside text-to-SQL. The points include a public rerun of the eval command. Its paired difference falls inside the lane's interval on five of the six points; on B4 v3 sampled, where both arms sit at the ceiling, it falls outside by one generation of 216, which changed sides between the two runs, so a suite at its ceiling does not resolve the sign of a difference that small.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-01
