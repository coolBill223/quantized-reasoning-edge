# Budget forcing vs truncation, llama.cpp GGUF, MATH-500, seed 44

At budget B the output is not cut: `\n</think>\n\nThe final answer is \boxed{` is appended (without `</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those of the 32k run (results/penalty/seed44), so *truncation* (offline: correct only if the final answer ends within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong going from truncation to forcing. *closed* = forced continuations that completed the `\boxed{}`. Total tokens include the forced string and continuation.

| config | budget | acc, truncation | acc, forcing | Δ pp | forced (hit B) | rescued / lost | acc among forced | closed | Mtok, truncation | Mtok, forcing |
|---|---|---|---|---|---|---|---|---|---|---|
| gguf-q3_k_m+pen2.0-nospace+force4k | 4k | 71.8 | 76.8 | +5.0 | 108 | 25 / 0 | 23.1 | 108/108 | 1.171 | 1.172 |
| gguf-q3_k_m+pen2.0-nospace+force8k | 8k | 78.4 | 79.6 | +1.2 | 45 | 6 / 0 | 13.3 | 44/45 | 1.456 | 1.457 |
| gguf-q3_k_m+pen2.0-nospace+force16k | 16k | 79.6 | 79.8 | +0.2 | 21 | 1 / 0 | 4.8 | 20/21 | 1.707 | 1.706 |
