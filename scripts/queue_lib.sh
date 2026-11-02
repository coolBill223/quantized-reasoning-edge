# Helpers for unattended queue scripts (source after cd to the repo root and source scripts/env.sh).
# Waits check files (outputs or completion lines), never processes or tmux sessions: a session outlives
# its command and pgrep -f also matches the tmux server's argv.

TOK=modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B
GGUF=outputs/modelzoo/gguf/DeepSeek-R1-Distill-Qwen-1.5B
FAILED=()

log() { echo "=== $(date '+%F %T') $*"; }

# wait_until <hours> <description> <cmd...>: poll cmd every minute until it succeeds; 1 after <hours>
wait_until() {
  local hours=$1 what=$2; shift 2
  local deadline=$(( $(date +%s) + hours * 3600 ))
  log "waiting for $what (at most ${hours} h)"
  until "$@"; do
    if [ "$(date +%s)" -ge $deadline ]; then log "FAILED wait: $what not reached after ${hours} h"; return 1; fi
    sleep 60
  done
  log "reached: $what"
}

# step <name> <cmd...>: run, log to logs/<queue>_<name>.log, record failure and go on
step() {
  local name=$1; shift
  log "start $name"
  if "$@" >> "logs/${QUEUE}_${name}.log" 2>&1; then
    log "done  $name"
  else
    log "FAILED $name (exit $?, see logs/${QUEUE}_${name}.log)"
    FAILED+=("$name")
  fi
}

# gen <name> <quant> <seed> <out_dir> [extra args]: one MATH-500 (500 problems) llama-server run
gen() {
  local name=$1 quant=$2 seed=$3 out=$4; shift 4
  step "${name}_s$seed" python scripts/generate_gguf.py --gguf "$GGUF-$quant.gguf" --tokenizer $TOK --parallel 12 \
    --config_name "$name" --dataset MATH-500 --max_samples 500 --seed "$seed" --out_dir "$out" "$@"
}
