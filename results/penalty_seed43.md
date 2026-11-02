# Overthinking-marker logit penalty (arXiv:2606.00206) on llama.cpp GGUF, MATH-500, seed 43

Penalty runs vs the same GGUF without penalty (results/gguf/seed43): same seed, problems, sampling. `paper` = the paper's 50 leading-space markers (49: " recheck" is two tokens); `nospace` additionally penalizes the no-space capitalized forms ("Wait", "But", "Alternatively", ... at paragraph start), our extension. Markers per 1k tokens counted on retokenized output.

## 1. Summary

| config | Δ acc pp | accuracy | truncated | untruncated acc | mean tokens | median tokens | markers / 1k tok (paper / nospace-only) |
|---|---|---|---|---|---|---|---|
| gguf-q3_k_m | – | 79.2 | 7.2% (36) | 84.9 (n=464) | 6831 | 3249 | 10.7 / 11.4 |
| gguf-q3_k_m+pen2.0-nospace | -1.8 | 77.4 | 2.2% (11) | 79.1 (n=489) | 3856 | 1981 | 2.2 / 1.9 |
| gguf-q4_k_m | – | 83.8 | 4.0% (20) | 87.1 (n=480) | 6296 | 2952 | 13.8 / 9.0 |
| gguf-q4_k_m+pen2.0-nospace | -2.4 | 81.4 | 0.8% (4) | 82.1 (n=496) | 3659 | 1985 | 2.3 / 1.8 |

## 2. Paired vs no penalty

Length ratio = geometric mean of tokens(penalty) / tokens(base) per problem. Untruncated Δ acc is over problems neither run truncated.

| config | gained / lost (McNemar) | truncation Fisher p | length ratio, all | length ratio, both correct | untruncated Δ acc pp | truncation fixed / new |
|---|---|---|---|---|---|---|
| gguf-q3_k_m+pen2.0-nospace | 32/41 (p=0.35) | 0.00025 | 0.61 | 0.67 (n=355) | -3.5 (n=454) | 35 / 10 |
| gguf-q4_k_m+pen2.0-nospace | 24/36 (p=0.16) | 0.0014 | 0.65 | 0.70 (n=383) | -2.9 (n=477) | 19 / 3 |
