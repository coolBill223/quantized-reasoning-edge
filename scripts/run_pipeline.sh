#!/bin/bash
# End to end: calibration traces -> AWQ/GPTQ W4/W3 -> eval -> CSV, for an eval config
# (default configs/pilot.yaml). Every step skips finished work and resumes interrupted work,
# so after a crash just rerun the same command:
#   tmux new -s pipeline scripts/run_pipeline.sh
#   tmux new -s full scripts/run_pipeline.sh configs/full.yaml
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
