# Answer-convergence early stopping vs budget forcing, llama.cpp GGUF, MATH-500

Offline on the 32k runs (results/gguf). *converge D k*: stop at the first point in the thinking where one answer has been stated k+1 times (first statement + k repeats) by detector D (strict: `\boxed{}` and "answer is …"; broad: also paragraph-initial "So/Therefore/Thus/Hence … is/= …"), then output it (cost: tokens so far + forced answer string + answer). Problems where it never fires keep the 32k output. Mean ± std over seeds; Mtok = total output tokens over the 500 problems.

## 1. Accuracy and tokens

| quant | method | seeds | accuracy | Mtok |
|---|---|---|---|---|
| gguf-bf16 | 32k | 42,43,44 | 85.7 ± 0.8 | 2.798 ± 0.217 |
| gguf-bf16 | force 8k | 42,43,44 | 84.9 ± 0.5 | 1.894 ± 0.071 |
| gguf-bf16 | force 16k | 42,43,44 | 85.9 ± 0.9 | 2.395 ± 0.133 |
| gguf-bf16 | converge strict k=2 | 42,43,44 | 85.1 ± 1.1 | 2.612 ± 0.220 |
| gguf-bf16 | converge strict k=3 | 42,43,44 | 85.5 ± 0.8 | 2.668 ± 0.200 |
| gguf-bf16 | converge broad k=2 | 42,43,44 | 66.7 ± 0.9 | 1.392 ± 0.050 |
| gguf-bf16 | converge broad k=3 | 42,43,44 | 73.7 ± 1.3 | 1.708 ± 0.082 |
| gguf-q4_k_m | 32k | 42,43,44 | 83.9 ± 0.1 | 3.266 ± 0.109 |
| gguf-q4_k_m | force 8k | 42,43,44 | 83.2 ± 1.1 | 2.063 ± 0.046 |
| gguf-q4_k_m | force 16k | 42,43,44 | 83.9 ± 0.7 | 2.708 ± 0.064 |
| gguf-q4_k_m | converge strict k=2 | 42,43,44 | 83.1 ± 0.3 | 2.957 ± 0.055 |
| gguf-q4_k_m | converge strict k=3 | 42,43,44 | 83.3 ± 0.1 | 3.017 ± 0.059 |
| gguf-q4_k_m | converge broad k=2 | 42,43,44 | 64.9 ± 1.6 | 1.516 ± 0.045 |
| gguf-q4_k_m | converge broad k=3 | 42,43,44 | 71.1 ± 0.4 | 1.837 ± 0.064 |
| gguf-q3_k_m | 32k | 42,43,44 | 80.0 ± 0.7 | 3.627 ± 0.184 |
| gguf-q3_k_m | force 8k | 42,43,44 | 80.1 ± 0.6 | 2.134 ± 0.030 |
| gguf-q3_k_m | force 16k | 42,43,44 | 80.4 ± 1.4 | 2.842 ± 0.094 |
| gguf-q3_k_m | converge strict k=2 | 42,43,44 | 79.1 ± 0.3 | 3.258 ± 0.133 |
| gguf-q3_k_m | converge strict k=3 | 42,43,44 | 79.4 ± 0.2 | 3.320 ± 0.150 |
| gguf-q3_k_m | converge broad k=2 | 42,43,44 | 60.0 ± 0.7 | 1.498 ± 0.019 |
| gguf-q3_k_m | converge broad k=3 | 42,43,44 | 66.1 ± 1.6 | 1.831 ± 0.031 |

## 2. Convergence stopping capped by budget forcing

Stop at convergence if it comes within B tokens, otherwise the budget-forcing result at B. Δ vs forcing alone at the same B.

| quant | method | seeds | accuracy | Mtok | Δ acc pp vs force | Δ tokens % vs force |
|---|---|---|---|---|---|---|
| gguf-bf16 | converge strict k=2 + force 8k | 42,43,44 | 84.5 ± 0.8 | 1.852 ± 0.070 | -0.4 ± +0.3 | -2 ± +0 |
| gguf-bf16 | converge strict k=2 + force 16k | 42,43,44 | 85.2 ± 0.9 | 2.298 ± 0.134 | -0.7 ± +0.3 | -4 ± +0 |
| gguf-bf16 | converge strict k=3 + force 8k | 42,43,44 | 84.7 ± 0.7 | 1.872 ± 0.067 | -0.2 ± +0.2 | -1 ± +0 |
| gguf-bf16 | converge strict k=3 + force 16k | 42,43,44 | 85.6 ± 0.9 | 2.334 ± 0.125 | -0.3 ± +0.3 | -3 ± +1 |
| gguf-bf16 | converge broad k=2 + force 8k | 42,43,44 | 66.9 ± 0.8 | 1.335 ± 0.032 | -18.0 ± +0.3 | -30 ± +1 |
| gguf-bf16 | converge broad k=2 + force 16k | 42,43,44 | 66.7 ± 0.9 | 1.380 ± 0.047 | -19.3 ± +0.8 | -42 ± +2 |
| gguf-bf16 | converge broad k=3 + force 8k | 42,43,44 | 74.1 ± 1.1 | 1.548 ± 0.057 | -10.8 ± +0.8 | -18 ± +1 |
| gguf-bf16 | converge broad k=3 + force 16k | 42,43,44 | 73.7 ± 1.3 | 1.658 ± 0.081 | -12.3 ± +0.9 | -31 ± +2 |
| gguf-q4_k_m | converge strict k=2 + force 8k | 42,43,44 | 82.9 ± 1.0 | 1.999 ± 0.031 | -0.3 ± +0.3 | -3 ± +1 |
| gguf-q4_k_m | converge strict k=2 + force 16k | 42,43,44 | 83.4 ± 0.3 | 2.553 ± 0.025 | -0.5 ± +0.4 | -6 ± +2 |
| gguf-q4_k_m | converge strict k=3 + force 8k | 42,43,44 | 82.8 ± 0.9 | 2.026 ± 0.035 | -0.4 ± +0.3 | -2 ± +1 |
| gguf-q4_k_m | converge strict k=3 + force 16k | 42,43,44 | 83.5 ± 0.1 | 2.598 ± 0.034 | -0.4 ± +0.6 | -4 ± +1 |
| gguf-q4_k_m | converge broad k=2 + force 8k | 42,43,44 | 65.5 ± 1.7 | 1.400 ± 0.011 | -17.7 ± +1.3 | -32 ± +1 |
| gguf-q4_k_m | converge broad k=2 + force 16k | 42,43,44 | 64.9 ± 1.6 | 1.478 ± 0.020 | -19.0 ± +0.9 | -45 ± +1 |
| gguf-q4_k_m | converge broad k=3 + force 8k | 42,43,44 | 71.7 ± 0.8 | 1.633 ± 0.024 | -11.5 ± +1.5 | -21 ± +1 |
| gguf-q4_k_m | converge broad k=3 + force 16k | 42,43,44 | 71.2 ± 0.5 | 1.770 ± 0.034 | -12.7 ± +0.5 | -35 ± +1 |
| gguf-q3_k_m | converge strict k=2 + force 8k | 42,43,44 | 79.3 ± 0.2 | 2.069 ± 0.031 | -0.9 ± +0.5 | -3 ± +0 |
| gguf-q3_k_m | converge strict k=2 + force 16k | 42,43,44 | 79.4 ± 0.7 | 2.685 ± 0.073 | -1.0 ± +0.7 | -6 ± +1 |
| gguf-q3_k_m | converge strict k=3 + force 8k | 42,43,44 | 79.5 ± 0.5 | 2.094 ± 0.033 | -0.6 ± +0.4 | -2 ± +0 |
| gguf-q3_k_m | converge strict k=3 + force 16k | 42,43,44 | 79.7 ± 0.8 | 2.726 ± 0.077 | -0.7 ± +0.7 | -4 ± +0 |
| gguf-q3_k_m | converge broad k=2 + force 8k | 42,43,44 | 60.5 ± 0.6 | 1.397 ± 0.028 | -19.6 ± +0.8 | -35 ± +1 |
| gguf-q3_k_m | converge broad k=2 + force 16k | 42,43,44 | 60.1 ± 0.7 | 1.458 ± 0.031 | -20.3 ± +1.8 | -49 ± +1 |
| gguf-q3_k_m | converge broad k=3 + force 8k | 42,43,44 | 67.1 ± 1.1 | 1.638 ± 0.023 | -13.1 ± +1.6 | -23 ± +0 |
| gguf-q3_k_m | converge broad k=3 + force 16k | 42,43,44 | 66.3 ± 1.2 | 1.765 ± 0.026 | -14.1 ± +2.6 | -38 ± +1 |

## 3. Diagnostics

*fired*: % of problems where stopping fires before the run ended. *position*: where in the thinking (% of its characters). *agree*: stopped answer equals the full run's final answer. *acc stopped vs full*: accuracy on the fired problems with stopping vs with the full 32k output. *tokens saved*: % of the 32k run's total tokens.

| quant | method | fired % | position % | agree % | acc stopped vs full | tokens saved % |
|---|---|---|---|---|---|---|
| gguf-bf16 | converge strict k=2 | 21.7 ± 1.4 | 92 ± 0 | 89.0 ± 1.7 | 61.2 ± 3.9 vs 63.9 ± 3.4 | 6.7 ± 1.3 |
| gguf-bf16 | converge strict k=3 | 12.7 ± 1.7 | 91 ± 1 | 87.0 ± 2.1 | 51.5 ± 4.6 vs 52.5 ± 5.0 | 4.6 ± 1.2 |
| gguf-bf16 | converge broad k=2 | 65.0 ± 1.9 | 69 ± 2 | 51.4 ± 0.4 | 49.6 ± 1.9 vs 78.9 ± 0.4 | 50.1 ± 2.6 |
| gguf-bf16 | converge broad k=3 | 48.2 ± 3.0 | 72 ± 3 | 52.5 ± 2.1 | 48.8 ± 3.8 vs 73.9 ± 0.3 | 38.8 ± 3.0 |
| gguf-q4_k_m | converge strict k=2 | 26.9 ± 2.2 | 89 ± 2 | 87.0 ± 1.5 | 61.8 ± 2.2 vs 64.5 ± 0.9 | 9.4 ± 2.9 |
| gguf-q4_k_m | converge strict k=3 | 16.9 ± 1.3 | 87 ± 2 | 83.7 ± 3.0 | 52.3 ± 1.5 vs 55.8 ± 1.4 | 7.6 ± 2.1 |
| gguf-q4_k_m | converge broad k=2 | 68.6 ± 0.6 | 66 ± 2 | 50.7 ± 3.2 | 49.8 ± 2.2 vs 77.4 ± 0.3 | 53.6 ± 0.2 |
| gguf-q4_k_m | converge broad k=3 | 53.5 ± 2.2 | 69 ± 0 | 53.1 ± 0.8 | 48.9 ± 0.6 vs 72.7 ± 0.5 | 43.7 ± 0.6 |
| gguf-q3_k_m | converge strict k=2 | 27.3 ± 2.7 | 88 ± 1 | 84.2 ± 1.7 | 60.2 ± 1.7 vs 63.3 ± 1.7 | 10.2 ± 1.0 |
| gguf-q3_k_m | converge strict k=3 | 17.3 ± 0.6 | 85 ± 1 | 82.3 ± 3.4 | 52.2 ± 1.9 vs 55.6 ± 2.0 | 8.5 ± 0.5 |
| gguf-q3_k_m | converge broad k=2 | 74.3 ± 2.0 | 64 ± 1 | 46.3 ± 0.7 | 47.2 ± 1.7 vs 74.1 ± 1.2 | 58.6 ± 1.6 |
| gguf-q3_k_m | converge broad k=3 | 59.7 ± 3.6 | 67 ± 2 | 48.4 ± 2.0 | 45.9 ± 1.4 vs 69.1 ± 2.1 | 49.4 ± 2.0 |
