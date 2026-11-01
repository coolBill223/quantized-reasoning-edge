#!/bin/bash
# End to end: calibration traces -> AWQ/GPTQ W4/W3 -> eval -> CSV, for an eval config
# (default configs/pilot.yaml). Every step skips finished work and resumes interrupted work,
# so after a crash just rerun the same command:
#   tmux new -s pipeline scripts/run_pipeline.sh
#   tmux new -s full scripts/run_pipeline.sh configs/full.yaml
#   tmux new -s gguf scripts/run_pipeline.sh configs/gguf.yaml   (llama.cpp GGUF bridge)
#   tmux new -s penalty scripts/run_pipeline.sh configs/penalty.yaml   (logit penalty on GGUF)
#   tmux new -s forcing scripts/run_pipeline.sh configs/forcing.yaml   (budget forcing on GGUF)
# Everything (status table, step markers, error summaries) is appended to logs/pipeline.log.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
CONFIG=${1:-configs/pilot.yaml}
exec > >(tee -a logs/pipeline.log) 2>&1

status() { echo "--- status $(date '+%F %T') $CONFIG"; python scripts/status.py --config "$CONFIG"; }

# run_step <name> <cmd...>: on failure, log the exception lines of every log the step wrote, then stop.
run_step() {
  local name=$1; shift
  local start; start=$(date '+%F %T')
  echo "=== $start $name"
  local rc=0
  "$@" || rc=$?
  [ $rc -eq 0 ] && return 0
  echo "!!! $(date '+%F %T') $name FAILED (exit $rc)"
  find logs -maxdepth 1 -name '*.log' ! -name pipeline.log -newermt "$start" | sort | while read -r log; do
    grep -aoE '[A-Za-z_.]*(Error|Exception): .*' "$log" | cut -c1-200 | awk '!seen[$0]++' | tail -3 \
      | sed "s|^|    $log: |"
  done
  status
  exit $rc
}

status
if grep -q '\.gguf' "$CONFIG"; then
  # GGUF bridge: llama.cpp conversion instead of calibration + AWQ/GPTQ
  run_step "1/3 GGUF convert + quantize (logs/gguf_convert.log)" bash -c 'scripts/gguf_convert.sh >> logs/gguf_convert.log 2>&1'
  run_step "2/3 eval ($CONFIG)" python scripts/run_eval.py --config "$CONFIG"
  if grep -q 'penalty:' "$CONFIG"; then
    run_step "3/3 penalty vs no penalty -> results/penalty.md" python scripts/penalty_report.py
  elif grep -q 'budget:' "$CONFIG"; then
    run_step "3/3 budget forcing vs truncation -> results/forcing.md" python scripts/forcing_report.py
  else
    run_step "3/3 analyze vs vLLM seed 42 -> results/gguf.md" \
      python scripts/analyze.py --raw_dir results/gguf/seed42 results/full/seed42 --datasets MATH-500 \
        --out results/gguf.md --title "GGUF (llama.cpp) vs vLLM, MATH-500, seed 42"
  fi
  echo "=== $(date '+%F %T') done"
  status
  exit 0
fi
run_step "1/4 calibration traces (logs/gen_calib.log)" bash -c 'scripts/gen_calib.sh >> logs/gen_calib.log 2>&1'
run_step "2/4 quantize AWQ + GPTQ, W4 + W3" scripts/quantize_all.sh
run_step "3/4 eval ($CONFIG)" python scripts/run_eval.py --config "$CONFIG"
if grep -q '^seeds:' "$CONFIG"; then
  run_step "4/4 analyze (mean ± std over seeds)" python scripts/analyze.py --config "$CONFIG"
else
  run_step "4/4 summarize -> results/pilot.csv" python scripts/summarize.py
fi
echo "=== $(date '+%F %T') done"
status
