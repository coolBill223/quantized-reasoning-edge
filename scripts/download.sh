#!/bin/bash
# Download model + datasets into the upstream-compatible layout (cwd = repo root).
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf

$HF download deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --local-dir modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B

# Evaluation
$HF download openai/gsm8k              --repo-type dataset --local-dir datasets/gsm8k
$HF download HuggingFaceH4/MATH-500    --repo-type dataset --local-dir datasets/MATH-500
# Calibration
$HF download mit-han-lab/pile-val-backup --repo-type dataset --local-dir datasets/pile-val-backup
$HF download AI-MO/NuminaMath-1.5      --repo-type dataset --local-dir datasets/NuminaMath-1.5
