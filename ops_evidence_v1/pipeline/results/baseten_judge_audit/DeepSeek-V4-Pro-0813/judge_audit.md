judge: DeepSeek-V4-Pro-0813

| suite | items graded (both arms) | judge score base | judge score v3 | pairwise: v3 / tie / base / inconsistent | judge = our verifier (base, v3) | judge's own read = ground truth | answer chars base / v3 | pairwise pick = the arm judged correct |
|---|---|---|---|---|---|---|---|---|
| canary100 | 100 | 1.56 | 1.56 | 4 / 79 / 10 / 7 | 0.97, 0.96 | n/a (format task) | 91 / 89 | 7/7 (1.00) |
| cf40 | 68 | 1.22 | 1.43 | 23 / 6 / 26 / 13 | 0.87, 0.88 | 116/136 | 1,085 / 326 | 22/22 (1.00) |
| id120 | 106 | 1.35 | 1.74 | 40 / 6 / 52 / 8 | 0.89, 0.95 | 202/212 | 1,028 / 323 | 27/27 (1.00) |
| ood120 | 112 | 1.17 | 1.63 | 52 / 8 / 35 / 17 | 0.93, 0.93 | 209/224 | 1,067 / 328 | 28/28 (1.00) |
| pert60 | 47 | 1.21 | 1.64 | 18 / 2 / 18 / 9 | 0.94, 0.94 | 90/94 | 981 / 334 | 12/12 (1.00) |
| real30 | 28 | 1.18 | 1.96 | 12 / 8 / 3 / 5 | 0.96, 0.96 | 55/56 | 915 / 322 | 10/11 (0.91) |
