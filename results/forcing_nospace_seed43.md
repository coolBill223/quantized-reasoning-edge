# Budget forcing vs truncation, llama.cpp GGUF, MATH-500, seed 43

At budget B the output is not cut: `\n</think>\n\nThe final answer is \boxed{` is appended (without `</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those of the 32k run (results/penalty/seed43), so *truncation* (offline: correct only if the final answer ends within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong going from truncation to forcing. *closed* = forced continuations that completed the `\boxed{}`. Total tokens include the forced string and continuation.

| config | budget | acc, truncation | acc, forcing | Δ pp | forced (hit B) | rescued / lost | acc among forced | closed | Mtok, truncation | Mtok, forcing |
|---|---|---|---|---|---|---|---|---|---|---|
| gguf-q3_k_m+pen2.0-nospace+force4k | 4k | 71.4 | 76.8 | +5.4 | 109 | 27 / 0 | 24.8 | 109/109 | 1.155 | 1.157 |
| gguf-q3_k_m+pen2.0-nospace+force8k | 8k | 76.0 | 77.2 | +1.2 | 52 | 6 / 0 | 11.5 | 51/52 | 1.455 | 1.456 |
| gguf-q3_k_m+pen2.0-nospace+force16k | 16k | 77.4 | 77.6 | +0.2 | 22 | 1 / 0 | 4.5 | 22/22 | 1.718 | 1.718 |
