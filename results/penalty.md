# Overthinking-marker logit penalty (arXiv:2606.00206) on llama.cpp GGUF, MATH-500, seed 42

Penalty runs vs the same GGUF without penalty (results/gguf/seed42): same seed, problems, sampling. `paper` = the paper's 50 leading-space markers (49: " recheck" is two tokens); `nospace` additionally penalizes the no-space capitalized forms ("Wait", "But", "Alternatively", ... at paragraph start), our extension. Markers per 1k tokens counted on retokenized output.

## 1. Summary

| config | Δ acc pp | accuracy | truncated | untruncated acc | mean tokens | median tokens | markers / 1k tok (paper / nospace-only) |
|---|---|---|---|---|---|---|---|
| gguf-bf16 | – | 85.0 | 2.8% (14) | 86.8 (n=486) | 6037 | 2825 | 12.6 / 10.5 |
| gguf-bf16+pen2.0 | -2.2 | 82.8 | 2.4% (12) | 84.8 (n=488) | 5305 | 2516 | 2.6 / 9.0 |
| gguf-bf16+pen2.0-nospace | -1.4 | 83.6 | 1.0% (5) | 84.4 (n=495) | 3411 | 1960 | 2.4 / 1.8 |
| gguf-q3_k_m | – | 80.2 | 9.0% (45) | 86.8 (n=455) | 7448 | 3312 | 12.1 / 12.2 |
| gguf-q3_k_m+pen1.0 | +0.8 | 81.0 | 9.6% (48) | 88.5 (n=452) | 7007 | 3077 | 4.7 / 11.4 |
| gguf-q3_k_m+pen2.0 | +0.0 | 80.2 | 7.4% (37) | 85.7 (n=463) | 6527 | 2619 | 2.6 / 12.8 |
| gguf-q3_k_m+pen2.0-nospace | -0.6 | 79.6 | 2.8% (14) | 81.9 (n=486) | 3973 | 2070 | 2.0 / 1.7 |
| gguf-q3_k_m+pen4.0 | -0.2 | 80.0 | 7.0% (35) | 85.4 (n=465) | 6207 | 2776 | 0.6 / 12.4 |
| gguf-q4_k_m | – | 84.0 | 4.6% (23) | 87.4 (n=477) | 6724 | 3090 | 12.8 / 10.5 |
| gguf-q4_k_m+pen2.0-nospace | -4.8 | 79.2 | 1.2% (6) | 80.2 (n=494) | 3921 | 2134 | 2.3 / 1.8 |

## 2. Paired vs no penalty

Length ratio = geometric mean of tokens(penalty) / tokens(base) per problem. Untruncated Δ acc is over problems neither run truncated.

| config | gained / lost (McNemar) | truncation Fisher p | length ratio, all | length ratio, both correct | untruncated Δ acc pp | truncation fixed / new |
|---|---|---|---|---|---|---|
| gguf-bf16+pen2.0 | 21/32 (p=0.17) | 0.84 | 0.90 | 0.91 (n=393) | -1.7 (n=476) | 12 / 10 |
| gguf-bf16+pen2.0-nospace | 21/28 (p=0.39) | 0.061 | 0.65 | 0.70 (n=397) | -1.2 (n=483) | 12 / 3 |
| gguf-q3_k_m+pen1.0 | 38/34 (p=0.72) | 0.83 | 0.90 | 0.91 (n=367) | +3.1 (n=424) | 28 / 31 |
| gguf-q3_k_m+pen2.0 | 36/36 (p=1) | 0.42 | 0.85 | 0.85 (n=365) | -0.9 (n=433) | 30 / 22 |
| gguf-q3_k_m+pen2.0-nospace | 39/42 (p=0.82) | 3.9e-05 | 0.58 | 0.65 (n=359) | -2.5 (n=448) | 38 / 7 |
| gguf-q3_k_m+pen4.0 | 33/34 (p=1) | 0.29 | 0.83 | 0.86 (n=367) | +0.2 (n=431) | 34 / 24 |
| gguf-q4_k_m+pen2.0-nospace | 16/40 (p=0.0018) | 0.002 | 0.65 | 0.70 (n=380) | -5.3 (n=471) | 23 / 6 |
