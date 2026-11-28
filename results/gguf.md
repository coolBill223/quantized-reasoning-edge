# GGUF (llama.cpp) vs vLLM, MATH-500, seed 42

First 500 problems per dataset, seed 42, one sample per problem. Paper: full test sets, mean ± std over 3 seeds. Binomial SE at n=500 is about 1.6–2.2 pp (accuracy 85–50%); ⚠ marks |Δ| > 5 pp.

## 1. Accuracy vs paper Table 1

| config | dataset | n | ours (± SE) | paper (± std) | Δ pp |
|---|---|---|---|---|---|
| bf16 | MATH-500 | 500 | 84.8 ± 1.6 | 84.7 ± 1.5 | +0.1 |
| awq-w4g128 | MATH-500 | 500 | 82.6 ± 1.7 | 81.4 ± 1.6 | +1.2 |
| gptq-w4g128 | MATH-500 | 500 | 84.0 ± 1.6 | 83.0 ± 1.0 | +1.0 |
| awq-w3g128 | MATH-500 | 500 | 45.4 ± 2.2 | 48.1 ± 0.3 | -2.7 |
| gptq-w3g128 | MATH-500 | 500 | 73.6 ± 2.0 | 75.3 ± 0.4 | -1.7 |
| gguf-bf16 | MATH-500 | 500 | 85.0 ± 1.6 | – | – |
| gguf-q3_k_m | MATH-500 | 500 | 80.2 ± 1.8 | – | – |
| gguf-q4_k_m | MATH-500 | 500 | 84.0 ± 1.6 | – | – |
| gguf-q8_0 | MATH-500 | 500 | 84.2 ± 1.6 | – | – |

## 2. Truncation (hit the 32768-token limit)

*official* = upstream-compatible grading (truncated text graded like any other: rightmost `\boxed{}`, else rightmost number/expression). *untruncated* = accuracy over problems that finished. *strict* = truncated counted wrong, over all n.

| config | dataset | truncation rate | official acc | untruncated acc | strict acc | truncated but graded correct |
|---|---|---|---|---|---|---|
| bf16 | MATH-500 | 4% (20) | 84.8 | 87.7 (n=480) | 84.2 | 3 |
| awq-w4g128 | MATH-500 | 5% (25) | 82.6 | 86.1 (n=475) | 81.8 | 4 |
| gptq-w4g128 | MATH-500 | 5% (27) | 84.0 | 88.2 (n=473) | 83.4 | 3 |
| awq-w3g128 | MATH-500 | 59% (293) | 45.4 | 73.9 (n=207) | 30.6 | 74 |
| gptq-w3g128 | MATH-500 | 13% (66) | 73.6 | 82.9 (n=434) | 72.0 | 8 |
| gguf-bf16 | MATH-500 | 3% (14) | 85.0 | 86.8 (n=486) | 84.4 | 3 |
| gguf-q3_k_m | MATH-500 | 9% (45) | 80.2 | 86.8 (n=455) | 79.0 | 6 |
| gguf-q4_k_m | MATH-500 | 5% (23) | 84.0 | 87.4 (n=477) | 83.4 | 3 |
| gguf-q8_0 | MATH-500 | 4% (20) | 84.2 | 87.7 (n=480) | 84.2 | 0 |

## 3. Output length

Paired ratio = tokens(quantized) / tokens(BF16) on the same problem, shown as median / geometric mean, split by whether the *quantized* answer is correct. Both sides are capped at ~32k tokens, which compresses ratios for looping configs.

| config | dataset | mean tokens | median tokens | ratio, quantized correct | ratio, quantized wrong |
|---|---|---|---|---|---|
| bf16 | MATH-500 | 5809 | 2812 | – | – |
| awq-w4g128 | MATH-500 | 6948 | 3384 | 1.16 / 1.17 (n=413) | 1.21 / 1.46 (n=87) |
| gptq-w4g128 | MATH-500 | 6261 | 2852 | 0.99 / 0.98 (n=420) | 1.30 / 1.48 (n=80) |
| awq-w3g128 | MATH-500 | 23170 | 32628 | 3.10 / 3.46 (n=227) | 6.97 / 5.70 (n=273) |
| gptq-w3g128 | MATH-500 | 8318 | 3269 | 0.96 / 1.00 (n=368) | 1.70 / 2.05 (n=132) |
| gguf-bf16 | MATH-500 | 6037 | 2825 | 0.98 / 0.98 (n=425) | 1.21 / 1.33 (n=75) |
| gguf-q3_k_m | MATH-500 | 7448 | 3312 | 1.05 / 1.10 (n=401) | 1.72 / 1.80 (n=99) |
| gguf-q4_k_m | MATH-500 | 6724 | 3090 | 1.06 / 1.05 (n=420) | 1.49 / 1.77 (n=80) |
| gguf-q8_0 | MATH-500 | 6004 | 2937 | 0.99 / 0.99 (n=421) | 1.12 / 1.27 (n=79) |
