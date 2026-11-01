#!/bin/bash
# Unattended queue after the budget-forcing run (tmux new -s queue scripts/queue_nospace.sh):
#   0. wait for the forcing pipeline to exit, then forcing_report.py -> results/forcing.md
#   1. nospace logit penalty (λ=2.0, paper+nospace markers), MATH-500 all 500, in priority order:
#      a. gguf-bf16 + nospace, seed 42        b. gguf-q4_k_m + nospace, seed 42
#      c. gguf-q3_k_m no penalty, seed 43, 44  d. gguf-q3_k_m + nospace, seed 43, 44
#   2. budget forcing at 4k/8k/16k on every nospace run, prefixes reused (--prefix_from), same penalty
#      during the forced continuation -> results/forcing_nospace_seed<S>.md
# After every group its report is regenerated. A failed group is logged (logs/queue.log, "FAILED")
# and skipped. Finished runs are skipped on rerun, interrupted ones resume, so rerunning is safe.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
exec > >(tee -a logs/queue.log) 2>&1

TOK=modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B
GGUF=outputs/modelzoo/gguf/DeepSeek-R1-Distill-Qwen-1.5B
NOSPACE=(--penalty 2.0 --markers paper+nospace)
FAILED=()

log() { echo "=== $(date '+%F %T') $*"; }

# step <name> <cmd...>: run, log to logs/queue_<name>.log, record failure and go on
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> "logs/queue_${name}.log" 2>&1; then
    log "done  $name"
  else
    log "FAILED $name (exit $?, see logs/queue_${name}.log)"
    FAILED+=("$name")
  fi
}

# gen <name> <quant> <seed> <out_dir> [extra args]: one 500-problem llama-server run
gen() {
  local name=$1 quant=$2 seed=$3 out=$4; shift 4
  step "$name" python scripts/generate_gguf.py --gguf "$GGUF-$quant.gguf" --tokenizer $TOK --parallel 12 \
    --config_name "$name" --dataset MATH-500 --max_samples 500 --seed "$seed" --out_dir "$out" "$@"
}

# ---- 0. budget forcing (tmux session forcing) ----
log "waiting for the forcing pipeline"
while pgrep -f "run_pipeline.sh configs/forcing.yaml" > /dev/null || pgrep -x llama-server > /dev/null; do
  sleep 60
done
step report_forcing python scripts/forcing_report.py

# ---- 1. nospace penalty ----
gen gguf-bf16+pen2.0-nospace BF16 42 results/penalty/seed42 "${NOSPACE[@]}"
step report_penalty_s42 python scripts/penalty_report.py
gen gguf-q4_k_m+pen2.0-nospace Q4_K_M 42 results/penalty/seed42 "${NOSPACE[@]}"
step report_penalty_s42 python scripts/penalty_report.py
for s in 43 44; do
  gen gguf-q3_k_m Q3_K_M $s results/gguf/seed$s
  step report_penalty_seeds python scripts/penalty_seeds_report.py
done
for s in 43 44; do
  gen gguf-q3_k_m+pen2.0-nospace Q3_K_M $s results/penalty/seed$s "${NOSPACE[@]}"
  step report_penalty_s$s python scripts/penalty_report.py --raw_dir results/penalty/seed$s \
    --base_dir results/gguf/seed$s --out results/penalty_seed$s.md
  step report_penalty_seeds python scripts/penalty_seeds_report.py
done

# ---- 2. budget forcing on the nospace runs ----
for run in "bf16 BF16 42" "q4_k_m Q4_K_M 42" "q3_k_m Q3_K_M 42" "q3_k_m Q3_K_M 43" "q3_k_m Q3_K_M 44"; do
  read -r q quant s <<< "$run"
  base=gguf-$q+pen2.0-nospace
  for k in 4 8 16; do
    gen "$base+force${k}k" "$quant" "$s" results/forcing_nospace/seed$s "${NOSPACE[@]}" \
      --budget $((k * 1024)) --prefix_from "results/penalty/seed$s/$base"
  done
  step report_forcing_nospace_s$s python scripts/forcing_report.py --raw_dir results/forcing_nospace/seed$s \
    --base_dir results/penalty/seed$s --out results/forcing_nospace_seed$s.md
done

log "queue finished; failed: ${FAILED[*]:-none}"
