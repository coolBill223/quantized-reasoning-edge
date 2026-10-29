# quantized-reasoning-edge

Weight-only quantization of small reasoning LLMs on a single consumer GPU
(RTX 5080, 16 GB). First target: **DeepSeek-R1-Distill-Qwen-1.5B**.

| Config | Method |
|---|---|
| BF16 | baseline |
| W4A16 g128 | AWQ, GPTQ |
| W3A16 g128 | AWQ, GPTQ |

Benchmarks (pilot): GSM8K and MATH-500, first 100 problems each.
Metrics: accuracy and mean output tokens → `results/*.csv`.

## Layout

```
configs/      experiment configs
scripts/      quantize / eval / summarize entry points
logs/         run logs (git-ignored)
results/      CSV summaries (raw generations git-ignored)
third_party/  reference code, git-ignored
              (ruikangliu/Quantized-Reasoning-Models)
```

## Reference

Liu et al., *Quantization Hurts Reasoning? An Empirical Study on Quantized
Reasoning Models*, COLM 2025. arXiv:2504.04823.
