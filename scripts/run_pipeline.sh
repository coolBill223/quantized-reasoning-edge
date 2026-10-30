#!/bin/bash
# Full pilot, end to end: calibration traces -> AWQ/GPTQ W4/W3 -> eval -> CSV.
# Every step skips finished work and resumes interrupted work, so after a crash just rerun:
#   tmux new -s pipeline 'scripts/run_pipeline.sh 2>&1 | tee -a logs/pipeline.log'
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh

step() { echo "=== $(date '+%F %T') $*"; }

step "1/4 calibration traces (logs/gen_calib.log)"
scripts/gen_calib.sh >> logs/gen_calib.log 2>&1
step "2/4 quantize AWQ + GPTQ, W4 + W3"
scripts/quantize_all.sh
step "3/4 eval (configs/pilot.yaml)"
python scripts/run_eval.py
step "4/4 summarize -> results/pilot.csv"
python scripts/summarize.py
step "done"
