# Budget forcing vs truncation, llama.cpp GGUF, MATH-500, seed 43

At budget B the output is not cut: `\n</think>\n\nThe final answer is \boxed{` is appended (without `</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those of the 32k run (results/gguf/seed43), so *truncation* (offline: correct only if the final answer ends within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong going from truncation to forcing. *closed* = forced continuations that completed the `\boxed{}`. Total tokens include the forced string and continuation.

| config | budget | acc, truncation | acc, forcing | Δ pp | forced (hit B) | rescued / lost | acc among forced | closed | Mtok, truncation | Mtok, forcing |
|---|---|---|---|---|---|---|---|---|---|---|
| gguf-bf16+force4k | 4k | 66.8 | 82.8 | +16.0 | 158 | 80 / 0 | 50.6 | 158/158 | 1.384 | 1.386 |
| gguf-bf16+force6k | 6k | 76.8 | 83.8 | +7.0 | 102 | 35 / 0 | 34.3 | 102/102 | 1.639 | 1.640 |
| gguf-bf16+force8k | 8k | 80.4 | 84.4 | +4.0 | 79 | 20 / 0 | 25.3 | 78/79 | 1.820 | 1.821 |
| gguf-bf16+force12k | 12k | 83.6 | 85.6 | +2.0 | 49 | 10 / 0 | 20.4 | 49/49 | 2.084 | 2.084 |
| gguf-bf16+force16k | 16k | 84.8 | 85.2 | +0.4 | 35 | 2 / 0 | 8.6 | 34/35 | 2.259 | 2.260 |
| gguf-q3_k_m+force4k | 4k | 57.6 | 78.4 | +20.8 | 200 | 104 / 0 | 52.0 | 200/200 | 1.474 | 1.477 |
| gguf-q3_k_m+force6k | 6k | 66.4 | 79.6 | +13.2 | 150 | 66 / 0 | 44.0 | 149/150 | 1.831 | 1.833 |
| gguf-q3_k_m+force8k | 8k | 72.2 | 80.0 | +7.8 | 115 | 39 / 0 | 33.9 | 115/115 | 2.098 | 2.099 |
| gguf-q3_k_m+force12k | 12k | 77.4 | 79.4 | +2.0 | 72 | 10 / 0 | 13.9 | 70/72 | 2.470 | 2.471 |
| gguf-q3_k_m+force16k | 16k | 78.0 | 79.2 | +1.2 | 57 | 6 / 0 | 10.5 | 55/57 | 2.733 | 2.734 |
| gguf-q4_k_m+force4k | 4k | 60.6 | 81.0 | +20.4 | 192 | 102 / 0 | 53.1 | 192/192 | 1.432 | 1.435 |
| gguf-q4_k_m+force6k | 6k | 70.0 | 82.8 | +12.8 | 141 | 64 / 0 | 45.4 | 141/141 | 1.764 | 1.766 |
| gguf-q4_k_m+force8k | 8k | 76.6 | 83.6 | +7.0 | 104 | 35 / 0 | 33.7 | 104/104 | 2.009 | 2.011 |
| gguf-q4_k_m+force12k | 12k | 80.2 | 84.2 | +4.0 | 77 | 20 / 0 | 27.3 | 77/77 | 2.387 | 2.388 |
| gguf-q4_k_m+force16k | 16k | 82.6 | 84.6 | +2.0 | 49 | 10 / 0 | 20.4 | 49/49 | 2.635 | 2.636 |
