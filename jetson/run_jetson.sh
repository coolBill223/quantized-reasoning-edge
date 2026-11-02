#!/bin/bash
# Default queue on the Jetson (tmux new -s jetson ./run_jetson.sh). For each model in $MODELS:
#   idle power once (idle/<model>.json, skipped if present), then MATH-500 first $N at the 32k cap and with
#   budget forcing at each of $BUDGETS, all --parallel 1 (exclusive per-problem energy); finally grade.py.
# Finished runs are skipped and interrupted ones resume, so rerunning is safe. A failed step is logged
# ("FAILED" in logs/run_jetson.log) and skipped. Completion: results/<config>/MATH-500.jsonl per run and the
# "run_jetson finished" line in logs/run_jetson.log.
#   N=50 MODELS="DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M" BUDGETS="8192" ./run_jetson.sh
set -uo pipefail
cd "$(dirname "$0")"
N=${N:-100}
SERVER=${SERVER:-$HOME/llama.cpp/build/bin/llama-server}
MODELS=${MODELS:-DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M DeepSeek-R1-Distill-Qwen-1.5B-Q8_0}
BUDGETS=${BUDGETS:-8192 16384}
CTX=${CTX:-32768}
mkdir -p logs results idle
exec > >(tee -a logs/run_jetson.log) 2>&1
FAILED=()

log() { echo "=== $(date '+%F %T') $*"; }
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> "logs/$name.log" 2>&1; then log "done  $name"; else log "FAILED $name (exit $?, see logs/$name.log)"; FAILED+=("$name"); fi
}

log "N=$N MODELS=$MODELS BUDGETS=$BUDGETS CTX=$CTX"
nvpmodel -q 2>/dev/null | sed 's/^/    /'
for m in $MODELS; do
  g=models/$m.gguf
  [ -e "$g" ] || { log "FAILED $m: $g missing (see models.md)"; FAILED+=("$m"); continue; }
  common=(--server "$SERVER" --gguf "$g" --max_model_length "$CTX")
  [ -e "idle/$m.json" ] || step "idle_$m" python3 measure_idle.py "${common[@]}" --out "idle/$m.json"
  idle=(); [ -e "idle/$m.json" ] && idle=(--idle "idle/$m.json")
  step "$m-32k" python3 eval_power.py "${common[@]}" --config_name "$m-32k" --max_samples "$N" "${idle[@]}"
  for b in $BUDGETS; do
    step "$m-force$((b / 1024))k" python3 eval_power.py "${common[@]}" --config_name "$m-force$((b / 1024))k" \
      --max_samples "$N" --budget "$b" "${idle[@]}"
  done
done

if python3 -c "import math_verify" 2> /dev/null; then
  step grade python3 grade.py results/*/MATH-500.jsonl --out results/summary.md
else
  log "math_verify not installed: grade on the workstation (python jetson/grade.py ...) or pip install math-verify==0.9.0"
fi
log "run_jetson finished; failed: ${FAILED[*]:-none}"
