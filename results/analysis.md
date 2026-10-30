# Pilot analysis

First 100 problems per dataset, seed 42, one sample per problem. Paper: full test sets, mean ± std over 3 seeds. Binomial SE at n=100 is about 3–5 pp, so |Δ| > 5 pp is ~1–1.5 SE, not by itself significant.

## 1. Accuracy vs paper Table 1

| config | dataset | n | ours (± SE) | paper (± std) | Δ pp |
|---|---|---|---|---|---|
| bf16 | GSM8K | 100 | 87.0 ± 3.4 | 84.5 ± 1.3 | +2.5 |
| awq-w4g128 | GSM8K | 100 | 83.0 ± 3.8 | 82.7 ± 0.7 | +0.3 |
| gptq-w4g128 | GSM8K | 100 | 86.0 ± 3.5 | 83.3 ± 0.6 | +2.7 |
| awq-w3g128 | GSM8K | 100 | 56.0 ± 5.0 | 64.5 ± 1.3 | -8.5 **⚠** |
| gptq-w3g128 | GSM8K | 100 | 78.0 ± 4.1 | 77.8 ± 0.7 | +0.2 |
| bf16 | MATH-500 | 100 | 90.0 ± 3.0 | 84.7 ± 1.5 | +5.3 **⚠** |
| awq-w4g128 | MATH-500 | 100 | 86.0 ± 3.5 | 81.4 ± 1.6 | +4.6 |
| gptq-w4g128 | MATH-500 | 100 | 89.0 ± 3.1 | 83.0 ± 1.0 | +6.0 **⚠** |
| awq-w3g128 | MATH-500 | 100 | 49.0 ± 5.0 | 48.1 ± 0.3 | +0.9 |
| gptq-w3g128 | MATH-500 | 100 | 78.0 ± 4.1 | 75.3 ± 0.4 | +2.7 |

## 2. Truncation (hit the 32768-token limit)

*official* = upstream-compatible grading (truncated text graded like any other: rightmost `\boxed{}`, else rightmost number/expression). *untruncated* = accuracy over problems that finished. *strict* = truncated counted wrong, over all n.

| config | dataset | truncation rate | official acc | untruncated acc | strict acc | truncated but graded correct |
|---|---|---|---|---|---|---|
| bf16 | GSM8K | 1% (1) | 87.0 | 86.9 (n=99) | 86.0 | 1 |
| awq-w4g128 | GSM8K | 6% (6) | 83.0 | 86.2 (n=94) | 81.0 | 2 |
| gptq-w4g128 | GSM8K | 4% (4) | 86.0 | 89.6 (n=96) | 86.0 | 0 |
| awq-w3g128 | GSM8K | 45% (45) | 56.0 | 80.0 (n=55) | 44.0 | 12 |
| gptq-w3g128 | GSM8K | 9% (9) | 78.0 | 83.5 (n=91) | 76.0 | 2 |
| bf16 | MATH-500 | 3% (3) | 90.0 | 92.8 (n=97) | 90.0 | 0 |
| awq-w4g128 | MATH-500 | 6% (6) | 86.0 | 91.5 (n=94) | 86.0 | 0 |
| gptq-w4g128 | MATH-500 | 5% (5) | 89.0 | 90.5 (n=95) | 86.0 | 3 |
| awq-w3g128 | MATH-500 | 55% (55) | 49.0 | 77.8 (n=45) | 35.0 | 14 |
| gptq-w3g128 | MATH-500 | 12% (12) | 78.0 | 87.5 (n=88) | 77.0 | 1 |

## 3. Output length

Paired ratio = tokens(quantized) / tokens(BF16) on the same problem, shown as median / geometric mean, split by whether the *quantized* answer is correct. Both sides are capped at ~32k tokens, which compresses ratios for looping configs.

| config | dataset | mean tokens | median tokens | ratio, quantized correct | ratio, quantized wrong |
|---|---|---|---|---|---|
| bf16 | GSM8K | 2645 | 1554 | – | – |
| awq-w4g128 | GSM8K | 4354 | 1829 | 1.12 / 1.09 (n=83) | 1.73 / 2.04 (n=17) |
| gptq-w4g128 | GSM8K | 3660 | 1557 | 1.07 / 0.98 (n=86) | 1.74 / 2.00 (n=14) |
| awq-w3g128 | GSM8K | 18480 | 21724 | 1.97 / 3.11 (n=56) | 14.24 / 10.02 (n=44) |
| gptq-w3g128 | GSM8K | 5130 | 1482 | 0.90 / 0.96 (n=78) | 2.81 / 2.30 (n=22) |
| bf16 | MATH-500 | 4943 | 2628 | – | – |
| awq-w4g128 | MATH-500 | 6133 | 3237 | 1.12 / 1.18 (n=86) | 1.68 / 1.45 (n=14) |
| gptq-w4g128 | MATH-500 | 5556 | 2640 | 1.00 / 1.05 (n=89) | 1.18 / 1.16 (n=11) |
| awq-w3g128 | MATH-500 | 22203 | 32638 | 2.70 / 3.23 (n=49) | 10.63 / 6.97 (n=51) |
| gptq-w3g128 | MATH-500 | 7555 | 2966 | 1.02 / 0.97 (n=78) | 2.39 / 2.80 (n=22) |
