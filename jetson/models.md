# GGUF models

Made on the workstation by `scripts/gguf_convert.sh` (HF BF16 → `convert_hf_to_gguf.py` → `llama-quantize`, no
imatrix), llama.cpp 0ec4027. Workstation path: `outputs/modelzoo/gguf/`. Copy them to `jetson/models/` and check them:

```bash
# on the workstation
rsync -av --progress outputs/modelzoo/gguf/DeepSeek-R1-Distill-Qwen-1.5B-{Q4_K_M,Q8_0}.gguf user@recomputer:~/quantized-reasoning-edge/jetson/models/
# on the Jetson
cd ~/quantized-reasoning-edge/jetson/models && sha256sum -c ../models.sha256 --ignore-missing
```

| file | size | weights GiB | KV cache per 32k slot (f16) | 5080 MATH-500 acc, 32k, seeds 42–44 |
|---|---|---|---|---|
| DeepSeek-R1-Distill-Qwen-1.5B-BF16.gguf | 3.56 GB | 3.3 | 0.88 GiB | 85.7 ± 0.8 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q8_0.gguf | 1.89 GB | 1.8 | 0.88 GiB | 84.2 (seed 42) |
| DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf | 1.12 GB | 1.0 | 0.88 GiB | 83.9 ± 0.1 |
| DeepSeek-R1-Distill-Qwen-1.5B-Q3_K_M.gguf | 0.92 GB | 0.9 | 0.88 GiB | 80.0 ± 0.7 |
| DeepSeek-R1-Distill-Qwen-7B-Q8_0.gguf | 8.10 GB | 7.5 | 1.75 GiB | results/7b.md (first 200) |
| DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf | 4.68 GB | 4.4 | 1.75 GiB | results/7b.md (first 200) |

KV per token = layers × 2 (K, V) × KV heads × head dim × 2 bytes: 1.5B 28 × 2 × 2 × 128 × 2 = 28 KiB,
7B 28 × 2 × 4 × 128 × 2 = 56 KiB. Jetson memory is shared by CPU and GPU, so weights + KV + ~1 GiB of
buffers must fit next to the OS (~1.5–2.5 GiB with a desktop):

- Orin NX / AGX Orin 16 GB and up: everything above at `--parallel 1`, 32k.
- Orin Nano / Orin NX 8 GB: the 1.5B quantizations at `--parallel 1`, 32k; 7B Q4_K_M only with a shorter
  context (`--max_model_length 16384`: 4.4 + 0.9 GiB); 7B Q8_0 and 1.5B BF16 + desktop are too tight.

The 1.5B and 7B distills share tokenizer and chat template (checked byte for byte), so one prompt file
(`data/math500.jsonl`) serves both.
