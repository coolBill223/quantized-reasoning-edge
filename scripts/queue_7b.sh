#!/bin/bash
# DeepSeek-R1-Distill-Qwen-7B on llama.cpp (tmux new -s 7b scripts/queue_7b.sh): GGUF Q4_K_M and Q8_0,
# MATH-500 first 200, seed 42, 32k cap, same server/sampling as the 1.5B GGUF runs. Slots per run sized so
# the f16 KV cache (1.75 GiB per 32k slot for 7B) fits 16 GB: Q4_K_M 5, Q8_0 3.
# Report after each run: size_report.py -> results/7b.md (7B vs 1.5B on the same 200 problems).
# Completion: results/7b/seed42/gguf-7b-<q>/MATH-500.jsonl (written only when a run is complete) and the
# "queue_7b finished" line in logs/queue_7b.log.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
QUEUE=queue_7b
source scripts/queue_lib.sh
exec > >(tee -a logs/queue_7b.log) 2>&1

SRC=modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-7B
TOK=$SRC
GGUF=outputs/modelzoo/gguf/DeepSeek-R1-Distill-Qwen-7B

step convert scripts/gguf_convert.sh $SRC "Q4_K_M Q8_0"
for run in "q4_k_m Q4_K_M 5" "q8_0 Q8_0 3"; do
  read -r q quant slots <<< "$run"
  gen gguf-7b-$q $quant 42 results/7b/seed42 --max_samples 200 --parallel $slots
  step report python scripts/size_report.py
done

log "queue_7b finished; failed: ${FAILED[*]:-none}"
