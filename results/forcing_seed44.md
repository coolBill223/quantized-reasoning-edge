# Budget forcing vs truncation, llama.cpp GGUF, MATH-500, seed 44

At budget B the output is not cut: `\n</think>\n\nThe final answer is \boxed{` is appended (without `</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those of the 32k run (results/gguf/seed44), so *truncation* (offline: correct only if the final answer ends within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong going from truncation to forcing. *closed* = forced continuations that completed the `\boxed{}`. Total tokens include the forced string and continuation.

| config | budget | acc, truncation | acc, forcing | Δ pp | forced (hit B) | rescued / lost | acc among forced | closed | Mtok, truncation | Mtok, forcing |
|---|---|---|---|---|---|---|---|---|---|---|
| gguf-bf16+force4k | 4k | 64.6 | 81.8 | +17.2 | 172 | 86 / 0 | 50.0 | 172/172 | 1.396 | 1.399 |
| gguf-bf16+force6k | 6k | 73.8 | 84.2 | +10.4 | 118 | 52 / 0 | 44.1 | 118/118 | 1.689 | 1.691 |
| gguf-bf16+force8k | 8k | 78.8 | 85.4 | +6.6 | 89 | 33 / 0 | 37.1 | 89/89 | 1.899 | 1.900 |
| gguf-bf16+force12k | 12k | 83.2 | 86.0 | +2.8 | 60 | 14 / 0 | 23.3 | 60/60 | 2.199 | 2.200 |
| gguf-bf16+force16k | 16k | 85.0 | 87.0 | +2.0 | 40 | 10 / 0 | 25.0 | 40/40 | 2.398 | 2.399 |
| gguf-q3_k_m+force4k | 4k | 56.6 | 79.4 | +22.8 | 212 | 114 / 0 | 53.8 | 212/212 | 1.518 | 1.521 |
| gguf-q3_k_m+force6k | 6k | 67.4 | 80.6 | +13.2 | 151 | 66 / 0 | 43.7 | 151/151 | 1.880 | 1.882 |
| gguf-q3_k_m+force8k | 8k | 72.2 | 80.8 | +8.6 | 119 | 43 / 0 | 36.1 | 119/119 | 2.150 | 2.152 |
| gguf-q3_k_m+force12k | 12k | 76.4 | 82.0 | +5.6 | 93 | 28 / 0 | 30.1 | 93/93 | 2.577 | 2.578 |
| gguf-q3_k_m+force16k | 16k | 79.2 | 82.0 | +2.8 | 67 | 15 / 1 | 22.4 | 67/67 | 2.906 | 2.907 |
| gguf-q4_k_m+force4k | 4k | 57.4 | 80.2 | +22.8 | 209 | 114 / 0 | 54.5 | 209/209 | 1.489 | 1.492 |
| gguf-q4_k_m+force6k | 6k | 71.0 | 83.8 | +12.8 | 137 | 64 / 0 | 46.7 | 137/137 | 1.836 | 1.838 |
| gguf-q4_k_m+force8k | 8k | 74.0 | 84.0 | +10.0 | 119 | 50 / 0 | 42.0 | 118/119 | 2.094 | 2.096 |
| gguf-q4_k_m+force12k | 12k | 81.0 | 85.2 | +4.2 | 72 | 21 / 0 | 29.2 | 72/72 | 2.476 | 2.477 |
| gguf-q4_k_m+force16k | 16k | 82.6 | 84.0 | +1.4 | 54 | 7 / 0 | 13.0 | 54/54 | 2.727 | 2.727 |
