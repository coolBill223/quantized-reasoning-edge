# Overthinking-marker logit penalty (arXiv:2606.00206) on llama.cpp GGUF, MATH-500, seed 44

Penalty runs vs the same GGUF without penalty (results/gguf/seed44): same seed, problems, sampling. `paper` = the paper's 50 leading-space markers (49: " recheck" is two tokens); `nospace` additionally penalizes the no-space capitalized forms ("Wait", "But", "Alternatively", ... at paragraph start), our extension. Markers per 1k tokens counted on retokenized output.

## 1. Summary

| config | Δ acc pp | accuracy | truncated | untruncated acc | mean tokens | median tokens | markers / 1k tok (paper / nospace-only) |
|---|---|---|---|---|---|---|---|
| gguf-q3_k_m | – | 80.6 | 8.6% (43) | 87.5 (n=457) | 7485 | 3324 | 12.1 / 12.7 |
| gguf-q3_k_m+pen2.0-nospace | -1.0 | 79.6 | 2.4% (12) | 81.6 (n=488) | 3891 | 1961 | 2.1 / 1.8 |
| gguf-q4_k_m | – | 83.8 | 4.2% (21) | 87.5 (n=479) | 6575 | 3215 | 12.1 / 9.1 |
| gguf-q4_k_m+pen2.0-nospace | -4.4 | 79.4 | 2.0% (10) | 81.0 (n=490) | 3984 | 1997 | 2.1 / 1.6 |

## 2. Paired vs no penalty

Length ratio = geometric mean of tokens(penalty) / tokens(base) per problem. Untruncated Δ acc is over problems neither run truncated.

| config | gained / lost (McNemar) | truncation Fisher p | length ratio, all | length ratio, both correct | untruncated Δ acc pp | truncation fixed / new |
|---|---|---|---|---|---|---|
| gguf-q3_k_m+pen2.0-nospace | 31/36 (p=0.63) | 2e-05 | 0.57 | 0.63 (n=367) | -2.9 (n=447) | 41 / 10 |
| gguf-q4_k_m+pen2.0-nospace | 22/44 (p=0.0092) | 0.066 | 0.63 | 0.68 (n=375) | -4.7 (n=471) | 19 / 8 |
