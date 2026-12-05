# quantized-reasoning-edge

Low-bit quantization, budget forcing, and the energy per correct answer of
reasoning LLMs on an edge GPU. ECE 6501 (Hardware/Software Co-Design) final
project, University of Virginia, Fall 2026.

- **Models and data:** DeepSeek-R1-Distill-Qwen-1.5B (main) and 7B on MATH-500.
- **Workstation:** RTX 5080 (16 GB) with vLLM and llama.cpp: reproduction of
  Liu et al., truncation analysis, logit penalty, and a budget-forcing sweep.
- **Edge device:** Jetson Orin NX 16 GB (reComputer J401) with llama.cpp GGUF:
  measured energy per correct answer across precision, budget, model size and
  power mode.

**Report:** `ECE_6501_Report.pdf`

**Results:** the "Final results index" at the top of `NOTES.md` lists every
table and figure in the report and the script that regenerates it.

## Layout

```
configs/      experiment configs
scripts/      quantize / generate / grade / report scripts (workstation)
jetson/       Jetson setup, power measurement, runs and results
analysis/     bootstrap statistics, energy model, report figures (analysis/fig/)
results/      workstation result tables (raw generations git-ignored)
logs/         run logs (git-ignored)
third_party/  reference code, git-ignored
              (ruikangliu/Quantized-Reasoning-Models)
```

## Reference

Liu et al., *Quantization Hurts Reasoning? An Empirical Study on Quantized
Reasoning Models*, COLM 2025. arXiv:2504.04823.
