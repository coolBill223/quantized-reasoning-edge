# GGUF ± nospace logit penalty (λ=2.0), MATH-500, seeds [42, 43, 44]

Mean ± std (sample std) over the finished seeds; no ± when only one seed is finished.

## 1. Per run

| config | seeds | accuracy | truncated % | untruncated acc | mean tokens | median tokens |
|---|---|---|---|---|---|---|
| gguf-bf16 | 42,43,44 | 85.7 ± 0.8 | 2.5 ± 0.6 | 87.4 ± 1.3 | 5596.3 ± 434.1 | 2775.5 ± 64.2 |
| gguf-bf16+pen2.0-nospace | 42 | 83.6 | 1.0 | 84.4 | 3410.9 | 1960.5 |
| gguf-q4_k_m | 42,43,44 | 83.9 ± 0.1 | 4.3 ± 0.3 | 87.3 ± 0.2 | 6531.6 ± 217.1 | 3085.3 ± 131.8 |
| gguf-q4_k_m+pen2.0-nospace | 42,43,44 | 80.0 ± 1.2 | 1.3 ± 0.6 | 81.1 ± 0.9 | 3854.8 ± 172.2 | 2038.5 ± 82.5 |
| gguf-q3_k_m | 42,43,44 | 80.0 ± 0.7 | 8.3 ± 0.9 | 86.4 ± 1.4 | 7254.5 ± 367.3 | 3294.7 ± 40.0 |
| gguf-q3_k_m+pen2.0-nospace | 42,43,44 | 78.9 ± 1.3 | 2.5 ± 0.3 | 80.9 ± 1.5 | 3906.4 ± 60.2 | 2004.2 ± 58.3 |

## 2. Paired, penalty vs no penalty

Per-seed deltas (penalty − no penalty), then mean ± std over seeds. Untruncated Δ acc is over problems neither run truncated. Length ratio = geometric mean of per-problem token ratios. gained/lost and truncation fixed/new are pooled over seeds.

| quant | seeds | Δ acc pp | gained / lost (McNemar) | Δ truncated pp | truncation fixed / new | untruncated Δ acc pp | length ratio |
|---|---|---|---|---|---|---|---|
| bf16 | 42 | -1.4 | 21/28 (p=0.39) | -1.8 | 12 / 3 | -1.2 | 0.65 |
| q4_k_m | 42,43,44 | -3.9 ± +1.3 | 62/120 (p=2.1e-05) | -2.9 ± +0.6 | 61 / 17 | -4.3 ± +1.2 | 0.64 ± 0.01 |
| q3_k_m | 42,43,44 | -1.1 ± +0.6 | 102/119 (p=0.28) | -5.8 ± +0.7 | 114 / 27 | -3.0 ± +0.5 | 0.59 ± 0.02 |
