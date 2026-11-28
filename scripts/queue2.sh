#!/bin/bash
# Second unattended queue (tmux new -s queue2 scripts/queue2.sh), after scripts/queue_nospace.sh:
#   0. wait until queue_nospace.sh is done: its last output results/forcing_nospace_seed44.md exists, or
#      (if that last group failed) its completion line is in logs/queue.log
#   1. 32k baselines, no penalty: gguf-bf16 and gguf-q4_k_m, seeds 43 and 44
#   2. gguf-q4_k_m + nospace penalty (λ=2.0), seeds 43 and 44
#   3. budget forcing, prefixes reused from the 32k runs: bf16/q4_k_m/q3_k_m, seeds 42-44, budgets
#      4k/6k/8k/12k/16k (seed 42 4k/8k/16k already exist)
# MATH-500 all 500. Reports after every group: penalty_seeds_report.py (results/penalty_seeds.md),
# penalty_report.py per seed (results/penalty_seed<S>.md), forcing_report.py per seed (results/forcing.md
# for 42, results/forcing_seed<S>.md) and forcing_seeds_report.py (results/forcing_seeds.md).
# A failed group is logged (logs/queue2.log, "FAILED") and skipped; finished runs are skipped on rerun.
set -uo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
QUEUE=queue2
source scripts/queue_lib.sh
exec > >(tee -a logs/queue2.log) 2>&1

NOSPACE=(--penalty 2.0 --markers paper+nospace)
quant() { case $1 in bf16) echo BF16;; q4_k_m) echo Q4_K_M;; q3_k_m) echo Q3_K_M;; esac; }

queue1_done() { [ -e results/forcing_nospace_seed44.md ] || grep -q "queue finished" logs/queue.log; }
wait_until 12 "queue_nospace.sh done (results/forcing_nospace_seed44.md or its completion line)" queue1_done \
  || { log "queue2 not started: the first queue did not finish"; exit 1; }

# ---- 1. 32k baselines ----
for q in bf16 q4_k_m; do
  for s in 43 44; do
    gen gguf-$q "$(quant $q)" $s results/gguf/seed$s
    step report_penalty_seeds python scripts/penalty_seeds_report.py
  done
done

# ---- 2. Q4_K_M + nospace ----
for s in 43 44; do
  gen gguf-q4_k_m+pen2.0-nospace Q4_K_M $s results/penalty/seed$s "${NOSPACE[@]}"
  step report_penalty_s$s python scripts/penalty_report.py --raw_dir results/penalty/seed$s \
    --base_dir results/gguf/seed$s --out results/penalty_seed$s.md
  step report_penalty_seeds python scripts/penalty_seeds_report.py
done

# ---- 3. budget forcing over seeds ----
for s in 42 43 44; do
  [ $s = 42 ] && out_md=results/forcing.md || out_md=results/forcing_seed$s.md
  for q in bf16 q4_k_m q3_k_m; do
    for k in 4 6 8 12 16; do
      gen "gguf-$q+force${k}k" "$(quant $q)" $s results/forcing/seed$s \
        --budget $((k * 1024)) --prefix_from "results/gguf/seed$s/gguf-$q"
    done
    step report_forcing_s$s python scripts/forcing_report.py --raw_dir results/forcing/seed$s \
      --base_dir results/gguf/seed$s --out $out_md
    step report_forcing_seeds python scripts/forcing_seeds_report.py
  done
done

log "queue2 finished; failed: ${FAILED[*]:-none}"
