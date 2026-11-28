# Generation-budget simulation (offline, from existing outputs)

A sample is correct at cap C only if it was correct and its final answer (last `\boxed{}`, else the extracted answer's last occurrence) ends within the first C output tokens. Total tokens = Σ min(output_tokens, C) over all problems of one seed. *truncated* = ran past C (or hit the original 32768 limit); *truncated token share* = tokens spent on truncated samples / total tokens. One seed. Plot: `gguf_budget.svg`.

## MATH-500 (500 problems)

| config | cap | accuracy % | total tokens | truncated % | truncated token share % |
|---|---|---|---|---|---|
| gguf-bf16 | 4k | 63.4 | 1421998 | 35.4 | 51.0 |
| gguf-bf16 | 8k | 76.8 | 1960872 | 20.8 | 43.4 |
| gguf-bf16 | 16k | 83.4 | 2524819 | 9.6 | 31.1 |
| gguf-bf16 | 32k | 85.0 | 3018434 | 2.8 | 15.2 |
| gguf-q8_0 | 4k | 61.4 | 1435246 | 37.0 | 52.8 |
| gguf-q8_0 | 8k | 75.8 | 1965392 | 20.2 | 42.1 |
| gguf-q8_0 | 16k | 82.6 | 2522630 | 9.6 | 31.2 |
| gguf-q8_0 | 32k | 84.2 | 3001919 | 4.0 | 21.7 |
| gguf-q4_k_m | 4k | 61.4 | 1484044 | 37.8 | 52.2 |
| gguf-q4_k_m | 8k | 74.8 | 2081601 | 23.2 | 45.7 |
| gguf-q4_k_m | 16k | 82.0 | 2759002 | 12.0 | 35.6 |
| gguf-q4_k_m | 32k | 84.0 | 3361786 | 4.6 | 22.3 |
| gguf-q3_k_m | 4k | 56.4 | 1508730 | 41.6 | 56.5 |
| gguf-q3_k_m | 8k | 72.4 | 2147625 | 23.8 | 45.4 |
| gguf-q3_k_m | 16k | 78.6 | 2882466 | 13.0 | 36.9 |
| gguf-q3_k_m | 32k | 80.2 | 3723768 | 9.0 | 39.4 |
