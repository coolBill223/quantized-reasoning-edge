#!/bin/bash
# Full pilot, end to end: calibration traces -> AWQ/GPTQ W4/W3 -> eval -> CSV.
# Every step skips finished work and resumes interrupted work, so after a crash just rerun:
#   tmux new -s pipeline scripts/run_pipeline.sh
# Everything (status table, step markers, error summaries) is appended to logs/pipeline.log.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
exec > >(tee -a logs/pipeline.log) 2>&1

status() { echo "--- status $(date '+%F %T')"; python scripts/status.py; }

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
run_step "1/4 calibration traces (logs/gen_calib.log)" bash -c 'scripts/gen_calib.sh >> logs/gen_calib.log 2>&1'
run_step "2/4 quantize AWQ + GPTQ, W4 + W3" scripts/quantize_all.sh
run_step "3/4 eval (configs/pilot.yaml)" python scripts/run_eval.py
run_step "4/4 summarize -> results/pilot.csv" python scripts/summarize.py
echo "=== $(date '+%F %T') done"
status
