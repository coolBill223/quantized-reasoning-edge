# Budget-forcing sweep: accuracy vs estimated Jetson energy

Accuracy: RTX 5080, vLLM 0.32, MATH-500 all 500 problems, seed 42, T = 0.6, top-p 0.95. Budget B = k × 1024 tokens: the first B tokens of the 32k run (`results/full/seed42/<base>`), then `\n</think>\n\nThe final answer is \boxed{` and ≤ 64 more tokens kept up to the closing brace (`scripts/generate.py --budget B --prefix_from`, `configs/budget_sweep.yaml`; same method as the GGUF forcing in results/forcing.md). 32k = the run itself, no forcing (control). *forced* = share of problems that hit B.

**Energy is an estimate**, not a measurement: what the same token counts would cost on the Jetson Orin NX (MAXN_SUPER, llama.cpp, one request at a time), from the position-binned energy model `analysis/energy_model.py` calibrated on the Jetson's 32k runs (BF16 → BF16, GPTQ-W4 → Q4_K_M, GPTQ-W3 → Q3_K_M). CI = bootstrap over the 500 problems (problem sampling only).

| precision (Jetson model) | budget | acc % [95 % CI] | truncated % | forced % | mean tokens | est. net J/correct [95 % CI] | est. gross J/correct [95 % CI] | est. Jetson h / 500 | acc % GGUF forcing (cross-check) |
|---|---|---|---|---|---|---|---|---|---|
| BF16 (BF16) | 2k | 71.8 [67.8, 75.8] | 0.0 | 66.2 | 1871 | 1988 [1870, 2123] | 2980 [2802, 3181] | 14.8 | – |
| BF16 (BF16) | 4k | 80.2 [76.6, 83.6] | 0.0 | 34.0 | 2817 | 2684 [2504, 2878] | 4022 [3752, 4313] | 22.2 | 80.6 |
| BF16 (BF16) | 6k | 83.2 [79.8, 86.4] | 0.0 | 26.0 | 3414 | 3146 [2906, 3408] | 4714 [4354, 5106] | 27.0 | 84.4 |
| BF16 (BF16) | 8k | 83.6 [80.2, 86.8] | 0.0 | 17.6 | 3852 | 3539 [3236, 3870] | 5302 [4847, 5798] | 30.6 | 84.8 |
| BF16 (BF16) | 16k | 85.2 [82.0, 88.2] | 0.0 | 8.6 | 4878 | 4443 [3954, 4979] | 6652 [5921, 7454] | 39.0 | 85.6 |
| BF16 (BF16) | 32k (none) | 84.8 [81.6, 88.0] | 4.0 | 0.0 | 5809 | 5384 [4647, 6226] | 8054 [6953, 9312] | 46.9 | – |
| GPTQ-W4 (Q4_K_M) | 2k | 71.0 [67.0, 74.8] | 0.0 | 68.4 | 1868 | 875 [822, 933] | 1371 [1288, 1462] | 7.3 | – |
| GPTQ-W4 (Q4_K_M) | 4k | 79.4 [75.6, 83.0] | 0.0 | 37.6 | 2879 | 1211 [1128, 1305] | 1895 [1766, 2043] | 11.3 | 77.8 |
| GPTQ-W4 (Q4_K_M) | 6k | 83.0 [79.6, 86.2] | 0.0 | 25.2 | 3497 | 1416 [1308, 1537] | 2214 [2046, 2404] | 13.8 | 81.4 |
| GPTQ-W4 (Q4_K_M) | 8k | 84.0 [80.8, 87.2] | 0.0 | 20.2 | 3959 | 1596 [1460, 1749] | 2494 [2281, 2732] | 15.7 | 82.0 |
| GPTQ-W4 (Q4_K_M) | 16k | 83.8 [80.6, 87.0] | 0.0 | 10.4 | 5073 | 2102 [1863, 2365] | 3276 [2906, 3684] | 20.5 | 83.2 |
| GPTQ-W4 (Q4_K_M) | 32k (none) | 84.0 [80.6, 87.2] | 5.4 | 0.0 | 6261 | 2685 [2293, 3119] | 4169 [3565, 4839] | 25.9 | – |
| GPTQ-W3 (Q3_K_M) | 2k | 71.2 [67.2, 75.2] | 0.0 | 68.4 | 1858 | 928 [871, 992] | 1574 [1477, 1682] | 9.5 | – |
| GPTQ-W3 (Q3_K_M) | 4k | 74.8 [70.8, 78.6] | 0.0 | 41.2 | 2939 | 1406 [1303, 1521] | 2381 [2207, 2575] | 15.1 | 75.8 |
| GPTQ-W3 (Q3_K_M) | 6k | 76.0 [72.2, 79.6] | 0.0 | 31.2 | 3661 | 1737 [1592, 1896] | 2937 [2692, 3207] | 18.9 | 79.2 |
| GPTQ-W3 (Q3_K_M) | 8k | 77.8 [74.2, 81.4] | 0.0 | 25.6 | 4234 | 1977 [1799, 2172] | 3339 [3039, 3668] | 22.0 | 79.6 |
| GPTQ-W3 (Q3_K_M) | 16k | 75.8 [72.0, 79.6] | 0.0 | 16.4 | 5881 | 2905 [2557, 3286] | 4884 [4301, 5522] | 31.1 | 80.0 |
| GPTQ-W3 (Q3_K_M) | 32k (none) | 73.6 [69.6, 77.4] | 13.2 | 0.0 | 8318 | 4468 [3782, 5232] | 7438 [6304, 8703] | 45.4 | – |

## Error sources of the energy estimate

- **Model fit**: on the Jetson's own runs the model reproduces total energy within 0.03 % (32k, in-sample) and +0.2 to +0.3 % (online force8k runs of BF16 and Q4_K_M, out of sample); per problem the median error is 0.1–0.4 % and the maximum 3.1 % (`analysis/energy_model.py`).
- **Engine / quantization mismatch** (largest, not quantified): token counts come from vLLM with GPTQ checkpoints on the 5080, the per-token cost from llama.cpp GGUF on the Jetson. GPTQ-W4 and Q4_K_M (or GPTQ-W3 and Q3_K_M) are different quantizations with different output lengths and accuracies, so each row is 'GPTQ's token counts at Q4_K_M's cost per token', not a run of either model on the Jetson.
- **Position model**: the cost per token is a function of position only, pooled over the 100 Jetson problems; bins beyond 20k tokens rest on the few problems that got that far (7–11 per run).
- **Forced answer**: re-prefill of prompt + B + forced string at the mean short-prompt prefill speed and the power at position B (as offline_force.py); prompt length taken as the calibration mean.
- **Measurement**: idle subtraction (net), tegrastats 100 ms sampling; Q3_K_M calibration problems 64–99 ran with a Claude Code session open on the Jetson (no visible effect, jetson/results/NOTES.md).
