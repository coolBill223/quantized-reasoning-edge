# Budget forcing vs truncation, llama.cpp GGUF, MATH-500, seed 42

At budget B the output is not cut: `\n</think>\n\nThe final answer is \boxed{` is appended (without `</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those of the 32k run (results/gguf/seed42), so *truncation* (offline: correct only if the final answer ends within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong going from truncation to forcing. *closed* = forced continuations that completed the `\boxed{}`. Total tokens include the forced string and continuation.

| config | budget | acc, truncation | acc, forcing | Δ pp | forced (hit B) | rescued / lost | acc among forced | closed | Mtok, truncation | Mtok, forcing |
|---|---|---|---|---|---|---|---|---|---|---|
| gguf-bf16+force1k | 1k | 20.0 | 80.0 | +60.0 | 4 | 3 / 0 | 75.0 | 4/4 | 0.005 | 0.005 |
| gguf-q3_k_m+force1k-fresh | 1k | 0.0 | 80.0 | +80.0 | 5 | 4 / 0 | 80.0 | 5/5 | 0.005 | 0.005 |
| gguf-q3_k_m+force1k | 1k | 0.0 | 60.0 | +60.0 | 5 | 3 / 0 | 60.0 | 5/5 | 0.005 | 0.005 |
| gguf-q3_k_m+force4k | 4k | 80.0 | 100.0 | +20.0 | 1 | 1 / 0 | 100.0 | 1/1 | 0.011 | 0.011 |
| gguf-q4_k_m+force1k | 1k | 0.0 | 100.0 | +100.0 | 5 | 5 / 0 | 100.0 | 5/5 | 0.005 | 0.005 |
