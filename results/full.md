# Full reproduction (MATH-500 500, GSM8K 100 problems, seeds 42, 43, 44)

All values are mean ± sample std over seeds; each metric is computed per seed first. Per-seed values: `results/full_per_seed.csv`.

## Accuracy vs paper Table 1

GSM8K here is the first 100 problems; the paper uses all 1319. Δ/σ = Δ / √(σ_ours² + σ_paper²); **⚠** marks |Δ/σ| > 2.

| config | dataset | n | seeds | ours | paper | Δ pp | Δ/σ |
|---|---|---|---|---|---|---|---|
| bf16 | MATH-500 | 500 | 3 | 85.0 ± 1.3 | 84.7 ± 1.5 | +0.3 | +0.2 |
| awq-w4g128 | MATH-500 | 500 | 3 | 82.5 ± 0.5 | 81.4 ± 1.6 | +1.1 | +0.7 |
| gptq-w4g128 | MATH-500 | 500 | 3 | 83.4 ± 1.4 | 83.0 ± 1.0 | +0.4 | +0.2 |
| awq-w3g128 | MATH-500 | 500 | 3 | 44.6 ± 0.7 | 48.1 ± 0.3 | -3.5 | -4.6 **⚠** |
| gptq-w3g128 | MATH-500 | 500 | 3 | 74.4 ± 0.7 | 75.3 ± 0.4 | -0.9 | -1.1 |
| bf16 | GSM8K | 100 | 3 | 88.3 ± 1.5 | 84.5 ± 1.3 | +3.8 | +1.9 |
| awq-w4g128 | GSM8K | 100 | 3 | 84.7 ± 2.1 | 82.7 ± 0.7 | +2.0 | +0.9 |
| gptq-w4g128 | GSM8K | 100 | 3 | 86.0 ± 2.0 | 83.3 ± 0.6 | +2.7 | +1.3 |
| awq-w3g128 | GSM8K | 100 | 3 | 59.0 ± 2.6 | 64.5 ± 1.3 | -5.5 | -1.9 |
| gptq-w3g128 | GSM8K | 100 | 3 | 76.3 ± 2.1 | 77.8 ± 0.7 | -1.5 | -0.7 |

## Truncation

*official* = upstream-compatible grading; *untruncated* = accuracy over problems that finished; *strict* = truncated counted wrong.

| config | dataset | truncation rate % | official acc | untruncated acc | strict acc |
|---|---|---|---|---|---|
| bf16 | MATH-500 | 3.6 ± 0.4 | 85.0 ± 1.3 | 87.9 ± 1.1 | 84.7 ± 1.3 |
| awq-w4g128 | MATH-500 | 5.2 ± 0.9 | 82.5 ± 0.5 | 86.2 ± 1.2 | 81.7 ± 0.4 |
| gptq-w4g128 | MATH-500 | 6.1 ± 0.8 | 83.4 ± 1.4 | 88.0 ± 0.6 | 82.6 ± 1.2 |
| awq-w3g128 | MATH-500 | 57.5 ± 4.8 | 44.6 ± 0.7 | 73.7 ± 2.5 | 31.3 ± 2.5 |
| gptq-w3g128 | MATH-500 | 12.6 ± 1.6 | 74.4 ± 0.7 | 83.0 ± 0.7 | 72.5 ± 0.8 |
| bf16 | GSM8K | 0.7 ± 0.6 | 88.3 ± 1.5 | 88.2 ± 1.6 | 87.7 ± 2.1 |
| awq-w4g128 | GSM8K | 3.7 ± 2.5 | 84.7 ± 2.1 | 86.8 ± 0.9 | 83.7 ± 3.1 |
| gptq-w4g128 | GSM8K | 2.7 ± 2.3 | 86.0 ± 2.0 | 88.4 ± 4.0 | 86.0 ± 2.0 |
| awq-w3g128 | GSM8K | 45.0 ± 3.0 | 59.0 ± 2.6 | 79.4 ± 0.6 | 43.7 ± 2.5 |
| gptq-w3g128 | GSM8K | 11.0 ± 2.0 | 76.3 ± 2.1 | 83.9 ± 2.5 | 74.7 ± 3.2 |

## Output length

Paired ratio = tokens(quantized) / tokens(BF16) on the same problem and seed, split by whether the quantized answer is correct; median and geometric mean per seed, then mean ± std over seeds.

| config | dataset | mean tokens | median tokens | ratio correct (median) | ratio correct (geomean) | ratio wrong (median) | ratio wrong (geomean) |
|---|---|---|---|---|---|---|---|
| bf16 | MATH-500 | 5806 ± 152 | 2827 ± 50 | – | – | – | – |
| awq-w4g128 | MATH-500 | 6924 ± 105 | 3346 ± 67 | 1.12 ± 0.04 | 1.12 ± 0.05 | 1.35 ± 0.15 | 1.57 ± 0.11 |
| gptq-w4g128 | MATH-500 | 6340 ± 360 | 2883 ± 140 | 0.99 ± 0.02 | 0.97 ± 0.02 | 1.27 ± 0.06 | 1.43 ± 0.09 |
| awq-w3g128 | MATH-500 | 23067 ± 1119 | 32592 ± 74 | 2.73 ± 0.66 | 3.29 ± 0.58 | 6.67 ± 0.28 | 5.83 ± 0.31 |
| gptq-w3g128 | MATH-500 | 8413 ± 250 | 3147 ± 107 | 0.96 ± 0.01 | 1.00 ± 0.00 | 1.87 ± 0.16 | 2.03 ± 0.03 |
| bf16 | GSM8K | 2433 ± 214 | 1432 ± 105 | – | – | – | – |
| awq-w4g128 | GSM8K | 3653 ± 786 | 1794 ± 173 | 1.18 ± 0.06 | 1.18 ± 0.11 | 1.47 ± 0.34 | 1.73 ± 0.39 |
| gptq-w4g128 | GSM8K | 3094 ± 850 | 1516 ± 37 | 1.05 ± 0.02 | 1.03 ± 0.04 | 1.81 ± 0.65 | 1.90 ± 0.90 |
| awq-w3g128 | GSM8K | 19113 ± 1065 | 25107 ± 4697 | 3.07 ± 1.24 | 3.98 ± 1.03 | 15.83 ± 2.27 | 12.07 ± 1.79 |
| gptq-w3g128 | GSM8K | 5785 ± 819 | 1749 ± 233 | 0.99 ± 0.08 | 1.06 ± 0.12 | 3.03 ± 0.39 | 3.44 ± 1.05 |
