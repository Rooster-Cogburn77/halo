### DeepSeek-V4-Pro-0813 — 1983 parsed records (57 cut off at max_tokens); usage {'prompt_tokens': 2411161, 'completion_tokens': 2044791, 'total_tokens': 4455952}

| suite | items graded (both arms) | judge score base | judge score v3 | pairwise: v3 / tie / base / inconsistent | judge = our verifier (base, v3) | judge's own read = ground truth | answer chars base / v3 | pairwise pick = the arm judged correct |
|---|---|---|---|---|---|---|---|---|
| canary100 | 100 | 1.56 | 1.56 | 4 / 79 / 10 / 7 | 0.97, 0.96 | n/a (format task) | 91 / 89 | 7/7 (1.00) |
| cf40 | 68 | 1.22 | 1.43 | 23 / 6 / 26 / 13 | 0.87, 0.88 | 116/136 | 1,085 / 326 | 22/22 (1.00) |
| id120 | 106 | 1.35 | 1.74 | 40 / 6 / 52 / 8 | 0.89, 0.95 | 202/212 | 1,028 / 323 | 27/27 (1.00) |
| ood120 | 112 | 1.17 | 1.63 | 52 / 8 / 35 / 17 | 0.93, 0.93 | 209/224 | 1,067 / 328 | 28/28 (1.00) |
| pert60 | 47 | 1.21 | 1.64 | 18 / 2 / 18 / 9 | 0.94, 0.94 | 90/94 | 981 / 334 | 12/12 (1.00) |
| real30 | 28 | 1.18 | 1.96 | 12 / 8 / 3 / 5 | 0.96, 0.96 | 55/56 | 915 / 322 | 10/11 (0.91) |

### DeepSeek-V4.1-Flash — 2040 parsed records (0 cut off at max_tokens); usage {'prompt_tokens': 2491541, 'completion_tokens': 2152175, 'total_tokens': 4643716}

| suite | items graded (both arms) | judge score base | judge score v3 | pairwise: v3 / tie / base / inconsistent | judge = our verifier (base, v3) | judge's own read = ground truth | answer chars base / v3 | pairwise pick = the arm judged correct |
|---|---|---|---|---|---|---|---|---|
| canary100 | 100 | 1.58 | 1.54 | 5 / 77 / 15 / 3 | 0.91, 0.95 | n/a (format task) | 91 / 89 | 13/13 (1.00) |
| cf40 | 80 | 1.21 | 1.40 | 27 / 1 / 40 / 12 | 0.85, 0.85 | 127/160 | 1,088 / 327 | 25/27 (0.93) |
| id120 | 120 | 1.27 | 1.77 | 48 / 0 / 69 / 3 | 0.88, 0.91 | 218/240 | 1,041 / 323 | 36/36 (1.00) |
| ood120 | 120 | 1.22 | 1.67 | 49 / 2 / 59 / 10 | 0.88, 0.93 | 221/240 | 1,073 / 328 | 31/33 (0.94) |
| pert60 | 60 | 1.15 | 1.57 | 26 / 0 / 31 / 3 | 0.85, 0.85 | 103/120 | 994 / 332 | 16/18 (0.89) |
| real30 | 30 | 1.33 | 1.93 | 16 / 2 / 8 / 4 | 0.93, 0.97 | 60/60 | 916 / 321 | 9/9 (1.00) |

### Agreement between judges

| judges | absolute verdict agreement | pairwise winner agreement (items both decided) |
|---|---|---|
| DeepSeek-V4-Pro-0813 vs DeepSeek-V4.1-Flash | 0.9411 (968 grades) | 0.9119 (420) |
