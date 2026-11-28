# Jetson MATH-500: accuracy, time and energy

Energy = integral of tegrastats total power (VDD_IN, or the sum of rails without it) over each problem's start-end (gross); net = gross minus idle power (measure_idle.py) x busy time, – without an idle measurement. Mean W (gross) = gross energy / busy time. wall h: – for offline estimates; † = run resumed after a gap, busy time (sum of latency_s) instead of wall clock.

| config | n | acc % | trunc % | forced | mean tok | median tok | mean s/problem | wall h | decode tok/s (median) | J/problem | net J/problem | gross mJ/token | net mJ/token | mean W (gross) | gross J/correct | net J/correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B-BF16-32k | 100 | 85.0 | 6.0 | 0 | 5955 | 2766 | 347.8 | 9.66 | 17.8 | 7032 | 4702 | 1180.9 | 789.6 | 20.2 | 8273 | 5532 |
| DeepSeek-R1-Distill-Qwen-1.5B-BF16-force8k | 100 | 86.0 | 0.0 | 18 | 3746 | 2766 | 213.0 | 5.92 | 17.8 | 4298 | 2871 | 1147.3 | 766.4 | 20.2 | 4998 | 3339 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q3_K_M-32k | 100 | 82.0 | 9.0 | 0 | 7574 | 3005 | 294.9 | 8.19† | 27.3 | 4927 | 2954 | 650.5 | 390.0 | 16.7 | 6008 | 3602 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q3_K_M-force16k-offline | 100 | 81.0 | 0.0 | 15 | 5782 | 3005 | 220.3 | – | 27.3 | 3637 | 2163 | 629.0 | 374.1 | 16.5 | 4490 | 2671 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q3_K_M-force8k-offline | 100 | 82.0 | 0.0 | 25 | 4139 | 3005 | 154.8 | – | 27.3 | 2538 | 1502 | 613.3 | 363.0 | 16.4 | 3095 | 1832 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-32k | 100 | 85.0 | 5.0 | 0 | 6195 | 2834 | 184.1 | 5.11 | 36.0 | 3455 | 2225 | 557.8 | 359.2 | 18.8 | 4065 | 2618 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force16k-offline | 100 | 85.0 | 0.0 | 11 | 5157 | 2834 | 150.2 | – | 36.0 | 2801 | 1797 | 543.1 | 348.5 | 18.6 | 3295 | 2114 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k-10W | 100 | 85.0 | 0.0 | 16 | 3704 | 3008 | 278.5 | 7.74 | 13.5 | 2641 | 1043 | 712.9 | 281.6 | 9.5 | 3107 | 1227 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k-15W | 100 | 85.0 | 0.0 | 16 | 3704 | 3008 | 261.8 | 7.27 | 14.4 | 2837 | 1096 | 765.8 | 295.9 | 10.8 | 3337 | 1289 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k-25W | 100 | 83.0 | 0.0 | 19 | 3907 | 2834 | 226.4 | 6.29 | 17.8 | 2590 | 1073 | 662.9 | 274.7 | 11.4 | 3120 | 1293 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k-MAXN_SUPER | 100 | 83.0 | 0.0 | 19 | 3907 | 2834 | 110.9 | 3.08 | 36.0 | 2060 | 1318 | 527.4 | 337.3 | 18.6 | 2482 | 1588 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k | 100 | 83.0 | 0.0 | 19 | 3907 | 2834 | 111.7 | 3.10 | 35.7 | 2065 | 1319 | 528.6 | 337.6 | 18.5 | 2488 | 1589 |
| DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-32k-MAXN_SUPER | 100 | 92.0 | 3.0 | 0 | 4695 | 2476 | 381.4 | 10.59 | 12.8 | 9175 | 6613 | 1954.3 | 1408.7 | 24.1 | 9973 | 7188 |
| DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-25W | 100 | 91.0 | 0.0 | 13 | 3293 | 2476 | 580.9 | 16.14 | 5.8 | 7815 | 3930 | 2372.9 | 1193.3 | 13.5 | 8588 | 4319 |
| DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-MAXN_SUPER | 100 | 91.0 | 0.0 | 13 | 3293 | 2476 | 261.4 | 7.26 | 12.8 | 6288 | 4524 | 1909.4 | 1373.6 | 24.1 | 6910 | 4971 |

## Paired comparisons

Same problems (idx). McNemar exact two-sided binomial test on the discordant pairs.

| A | B | n | Δ acc pp (A−B) | only A correct | only B correct | both correct | McNemar p (exact) |
|---|---|---|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-MAXN_SUPER | DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k-MAXN_SUPER | 100 | +8.0 | 10 | 2 | 81 | 0.0386 |
| DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-MAXN_SUPER | DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-32k-MAXN_SUPER | 100 | -1.0 | 1 | 2 | 90 | 1.0000 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k | DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-32k | 100 | -2.0 | 2 | 4 | 81 | 0.6875 |
| DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-25W | DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-MAXN_SUPER | 100 | +0.0 | 0 | 0 | 91 | 1.0000 |
