# Budget forcing vs truncation, llama.cpp GGUF, MATH-500, seed 42

At budget B the output is not cut: `\n</think>\n\nThe final answer is \boxed{` is appended (without `</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those of the 32k run (results/penalty/seed42), so *truncation* (offline: correct only if the final answer ends within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong going from truncation to forcing. *closed* = forced continuations that completed the `\boxed{}`. Total tokens include the forced string and continuation.

| config | budget | acc, truncation | acc, forcing | Δ pp | forced (hit B) | rescued / lost | acc among forced | closed | Mtok, truncation | Mtok, forcing |
|---|---|---|---|---|---|---|---|---|---|---|
| gguf-bf16+pen2.0-nospace+force4k | 4k | 74.8 | 80.8 | +6.0 | 94 | 30 / 0 | 31.9 | 94/94 | 1.151 | 1.152 |
| gguf-bf16+pen2.0-nospace+force8k | 8k | 82.6 | 83.8 | +1.2 | 34 | 6 / 0 | 17.6 | 33/34 | 1.393 | 1.394 |
| gguf-bf16+pen2.0-nospace+force16k | 16k | 83.6 | 83.6 | +0.0 | 14 | 0 / 0 | 0.0 | 13/14 | 1.579 | 1.579 |
| gguf-q3_k_m+pen2.0-nospace+force4k | 4k | 71.4 | 78.6 | +7.2 | 107 | 36 / 0 | 33.6 | 106/107 | 1.186 | 1.187 |
| gguf-q3_k_m+pen2.0-nospace+force8k | 8k | 78.0 | 80.6 | +2.6 | 50 | 13 / 0 | 26.0 | 49/50 | 1.475 | 1.476 |
| gguf-q3_k_m+pen2.0-nospace+force16k | 16k | 79.6 | 80.0 | +0.4 | 22 | 2 / 0 | 9.1 | 22/22 | 1.726 | 1.725 |
| gguf-q4_k_m+pen2.0-nospace+force4k | 4k | 68.8 | 77.6 | +8.8 | 125 | 44 / 0 | 35.2 | 125/125 | 1.227 | 1.229 |
| gguf-q4_k_m+pen2.0-nospace+force8k | 8k | 78.2 | 79.6 | +1.4 | 47 | 7 / 0 | 14.9 | 47/47 | 1.546 | 1.547 |
| gguf-q4_k_m+pen2.0-nospace+force16k | 16k | 78.8 | 78.8 | +0.0 | 18 | 0 / 0 | 0.0 | 18/18 | 1.797 | 1.797 |
