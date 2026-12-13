# Submission

## Track

- Track: `ft-mistral`
- Partner tracks: `firecrawl`, `nebius`
- Team lead: `@Rooster-Cogburn77`
- Public branch: `ft-mistral`
- Base commit: `2e91de0e3aab1387d608845ecc3ec119c7924775`

## Result

- OOD strict pass: 66.13% (123/186) vs base 16.13% and R1 55.38%
- Seen (3-seed): 73.72% (115/156) vs base 23.08%
- Adversarial (3-seed): 82.14% (207/252) vs base 30.95%
- Canary (greedy): 71.00% (71/100) vs base 73.00%
- Max truncation: 0.0000; hardware: 2x RTX 3090 48GB (sm_86, FSDP2 SDPA + TP=2 vLLM 0.32.0)

## How to reproduce

- Judge eval: `bash ft_mistral/jobs/eval_judge_public.sh`; verifier: `ft_mistral/pipeline/web_ground_verifier.py`

## Platforms used

- Firecrawl (`ft_mistral/pipeline/firecrawl_corpus.py`): CLI `/batch/scrape` 36 live URLs across 9 domains (36 credits, $0 personal).
- Nebius Token Factory (`ft_mistral/pipeline/nebius_teacher.py`): 303 verified traces (164 retry calls, 186,575 tokens, $0.2798 credits, $0 personal).
- Compute: 2x RTX 3090 48GB (sm_86, FSDP2 SDPA + TP=2 vLLM 0.32.0) ($0 personal spend).

## Limits

- One task schema, one paired run (2x RTX 3090 48GB (sm_86, FSDP2 SDPA + TP=2 vLLM 0.32.0)); all numbers come strictly from the signed cert JSON.

## Acknowledgment

- Rules read and accepted by: @Rooster-Cogburn77, 2026-12-12
