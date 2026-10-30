#!/bin/bash
# GPTQ reasoning calibration set: the model's own traces on the first 256 NuminaMath-1.5
# problems (upstream scripts/data/gen_calib.sh). -> datasets/gen_data/<model>/NuminaMath-1.5.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
model=${1:-modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B}
python scripts/generate.py --model "$model" --dataset NuminaMath-1.5 --max_samples 256
