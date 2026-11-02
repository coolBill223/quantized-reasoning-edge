# Budget forcing vs truncation, llama.cpp GGUF, MATH-500, seed 42

At budget B the output is not cut: `\n</think>\n\nThe final answer is \boxed{` is appended (without `</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those of the 32k run (results/gguf/seed42), so *truncation* (offline: correct only if the final answer ends within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong going from truncation to forcing. *closed* = forced continuations that completed the `\boxed{}`. Total tokens include the forced string and continuation.

| config | budget | acc, truncation | acc, forcing | Δ pp | forced (hit B) | rescued / lost | acc among forced | closed | Mtok, truncation | Mtok, forcing |
|---|---|---|---|---|---|---|---|---|---|---|
| gguf-bf16+force4k | 4k | 63.4 | 80.6 | +17.2 | 177 | 86 / 0 | 48.6 | 177/177 | 1.422 | 1.425 |
| gguf-bf16+force6k | 6k | 72.8 | 84.4 | +11.6 | 127 | 58 / 0 | 45.7 | 127/127 | 1.723 | 1.725 |
| gguf-bf16+force8k | 8k | 76.8 | 84.8 | +8.0 | 104 | 40 / 0 | 38.5 | 104/104 | 1.961 | 1.962 |
| gguf-bf16+force12k | 12k | 81.8 | 85.6 | +3.8 | 66 | 19 / 0 | 28.8 | 66/66 | 2.297 | 2.298 |
| gguf-bf16+force16k | 16k | 83.4 | 85.6 | +2.2 | 48 | 11 / 0 | 22.9 | 48/48 | 2.525 | 2.526 |
| gguf-q3_k_m+force4k | 4k | 56.4 | 75.8 | +19.4 | 208 | 97 / 0 | 46.6 | 207/208 | 1.509 | 1.512 |
| gguf-q3_k_m+force6k | 6k | 67.2 | 79.2 | +12.0 | 152 | 60 / 0 | 39.5 | 152/152 | 1.871 | 1.873 |
| gguf-q3_k_m+force8k | 8k | 72.4 | 79.6 | +7.2 | 119 | 36 / 0 | 30.3 | 119/119 | 2.148 | 2.149 |
| gguf-q3_k_m+force12k | 12k | 76.0 | 80.2 | +4.2 | 89 | 22 / 1 | 24.7 | 89/89 | 2.573 | 2.574 |
| gguf-q3_k_m+force16k | 16k | 78.6 | 80.0 | +1.4 | 65 | 8 / 1 | 13.8 | 65/65 | 2.882 | 2.883 |
| gguf-q4_k_m+force4k | 4k | 61.4 | 77.8 | +16.4 | 189 | 82 / 0 | 43.4 | 188/189 | 1.484 | 1.487 |
| gguf-q4_k_m+force6k | 6k | 69.8 | 81.4 | +11.6 | 143 | 58 / 0 | 40.6 | 142/143 | 1.819 | 1.821 |
| gguf-q4_k_m+force8k | 8k | 74.8 | 82.0 | +7.2 | 116 | 36 / 0 | 31.0 | 116/116 | 2.082 | 2.083 |
| gguf-q4_k_m+force12k | 12k | 80.4 | 82.8 | +2.4 | 75 | 12 / 0 | 16.0 | 75/75 | 2.486 | 2.487 |
| gguf-q4_k_m+force16k | 16k | 82.0 | 83.2 | +1.2 | 60 | 6 / 0 | 10.0 | 60/60 | 2.759 | 2.760 |
