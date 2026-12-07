judge: DeepSeek-V4.1-Flash

| suite | items graded (both arms) | judge score base | judge score v3 | pairwise: v3 / tie / base / inconsistent | judge = our verifier (base, v3) | judge's own read = ground truth | answer chars base / v3 | pairwise pick = the arm judged correct |
|---|---|---|---|---|---|---|---|---|
| canary100 | 100 | 1.58 | 1.54 | 5 / 77 / 15 / 3 | 0.91, 0.95 | n/a (format task) | 91 / 89 | 13/13 (1.00) |
| cf40 | 80 | 1.21 | 1.40 | 27 / 1 / 40 / 12 | 0.85, 0.85 | 127/160 | 1,088 / 327 | 25/27 (0.93) |
| id120 | 120 | 1.27 | 1.77 | 48 / 0 / 69 / 3 | 0.88, 0.91 | 218/240 | 1,041 / 323 | 36/36 (1.00) |
| ood120 | 120 | 1.22 | 1.67 | 49 / 2 / 59 / 10 | 0.88, 0.93 | 221/240 | 1,073 / 328 | 31/33 (0.94) |
| pert60 | 60 | 1.15 | 1.57 | 26 / 0 / 31 / 3 | 0.85, 0.85 | 103/120 | 994 / 332 | 16/18 (0.89) |
| real30 | 30 | 1.33 | 1.93 | 16 / 2 / 8 / 4 | 0.93, 0.97 | 60/60 | 916 / 321 | 9/9 (1.00) |
