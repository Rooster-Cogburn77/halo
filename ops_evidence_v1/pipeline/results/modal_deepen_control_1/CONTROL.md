| arm | condition | parse errors | mean item F1 | unstated P/R | raw sources P/R | tools P/R | validators P/R | false positives/item | rewrite coverage |
|---|---|---|---|---|---|---|---|---|---|
| base | meta | 0 | 0.637 | 0.43/0.74 | 0.56/0.81 | 0.57/0.76 | 0.61/0.87 | 2.95 | 0.97 |
| base | plain | 0 | 0.664 | 0.51/0.68 | 0.69/0.70 | 0.68/0.65 | 0.75/0.72 | 1.63 | 0.84 |
| v3 | meta | 0 | 0.598 | 0.51/0.64 | 0.78/0.58 | 0.76/0.54 | 0.66/0.53 | 1.43 | 0.84 |
| v3 | plain | 0 | 0.561 | 0.57/0.50 | 0.89/0.47 | 0.83/0.43 | 0.85/0.41 | 0.65 | 0.76 |

| paired contrast | n | mean diff | 95% interval | wins / ties / losses |
|---|---|---|---|---|
| base: meta - plain | 44 | -0.0262 | [-0.0498, -0.003] | 16 / 0 / 28 |
| v3: meta - plain | 44 | 0.0366 | [0.0101, 0.0637] | 32 / 0 / 12 |
| v3 - base (plain) | 44 | -0.1024 | [-0.133, -0.0735] | 7 / 0 / 37 |
| v3 - base (meta) | 44 | -0.0395 | [-0.065, -0.0131] | 12 / 0 / 32 |
