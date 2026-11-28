#!/bin/bash
# Power-mode sweep: Q4_K_M with budget forcing at 8k (online, --parallel 1, N problems) in each nvpmodel mode of
# $MODES (mode names as in /etc/nvpmodel.conf). Switching modes needs sudo and is done by hand; this script never
# changes nvpmodel / jetson_clocks. Order:
#   1. wait for results/queue.done (the main queue has finished);
#   2. for each mode: wait until `nvpmodel -q` reports it, settle $SETTLE s, measure idle power in that mode
#      (idle/<model>-<mode>.json), run eval_power.py as <model>-force8k-<mode>, check that the mode did not change,
#      write results/sweep_<mode>.done (first line "ok" or "INVALID: ...");
#   3. results/sweep.done. Then switch back to MAXN_SUPER by hand; the script waits for it ($RESTORE) and writes
#      results/power_mode_restored.txt. A mode run counts as ok only with N distinct idx in its MATH-500.jsonl.
# Waits are on files / nvpmodel -q, with a timeout. Resumable like queue_full.sh (finished steps are skipped).
#   tmux new -d -s sweep ./power_sweep.sh          MODES="15W 25W" by default
# B=<tokens> (default 8192) sets the budget, B=0 runs without forcing: config <model>-32k-<mode>, done file
# sweep_<model>-32k-<mode>.done, idle measured fresh into idle/<model>-32k-<mode>.json (force8k keeps its old names).
set -uo pipefail
cd "$(dirname "$0")"
N=${N:-100}; CTX=32768
B=${B:-8192}                  # budget forcing at B tokens; B=0: no forcing (plain 32k run)
[ "$B" = 0 ] && FT=32k || FT=force$((B / 1024))k
MODES=${MODES:-15W 25W}
WAIT_H=${WAIT_H:-36}          # max wait for the queue and for each mode switch
SETTLE=${SETTLE:-60}
S=$HOME/llama.cpp/build/bin/llama-server
SX=${CACHE_RAM:+--cache_ram $CACHE_RAM}   # CACHE_RAM=0: no host prompt cache (needed for 7B on 16 GB)
M0=DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M
M=${M:-$M0}                   # other GGUF in models/: M=DeepSeek-R1-Distill-Qwen-7B-Q4_K_M MODES=MAXN_SUPER ./power_sweep.sh
mkdir -p logs results idle
exec > >(tee -a logs/power_sweep.log) 2>&1
log() { echo "=== $(date "+%F %T") $*"; }
mode() { nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: //p'; }
# completed = distinct idx 0..N-1 in the final output file (not process / tmux state)
nrec() { python3 -c 'import json,sys; print(len({json.loads(l)["idx"] for l in open(sys.argv[1]) if l.strip()} & set(range(int(sys.argv[2])))))' "$1" "$N" 2>/dev/null || echo 0; }

log "sweep start: M=$M ${CACHE_RAM:+CACHE_RAM=$CACHE_RAM }MODES=$MODES N=$N budget=$B SETTLE=$SETTLE; current mode $(mode)"
deadline=$(( $(date +%s) + WAIT_H * 3600 ))
until [ -e results/queue.done ]; do
  [ $(date +%s) -gt $deadline ] && { log "TIMEOUT waiting for results/queue.done"; exit 2; }
  sleep 300
done
log "main queue done: $(head -1 results/queue.done)"

for md in $MODES; do
  T=$md; [ "$M" = "$M0" ] || T=$M-$md   # done / power_mode file tag (default model keeps sweep_<mode>.done)
  I=idle/$M-$md.json
  [ "$B" = 8192 ] || { T=$M-$FT-$md; I=idle/$M-$FT-$md.json; }
  [ -e results/sweep_$T.done ] && { log "skip $T (done)"; continue; }
  c=$M-$FT-$md
  log "waiting for power mode $md (now $(mode)); switch with: sudo nvpmodel -m <id of $md>"
  deadline=$(( $(date +%s) + WAIT_H * 3600 ))
  until [ "$(mode)" = "$md" ]; do
    [ $(date +%s) -gt $deadline ] && { log "TIMEOUT waiting for mode $md"; exit 3; }
    sleep 60
  done
  log "mode is $md; settle ${SETTLE}s"; sleep "$SETTLE"
  nvpmodel -q > results/power_mode_$T.txt 2>&1
  if [ ! -e $I ]; then
    log "start idle $I"
    python3 measure_idle.py --server $S --gguf models/$M.gguf --max_model_length $CTX $SX --out $I \
      >> logs/idle_$(basename $I .json).log 2>&1 || { log "FAILED idle $md ($I)"; exit 4; }
    log "done  idle $I"
  fi
  [ "$(mode)" = "$md" ] || { log "mode changed during idle ($(mode)); remove $I and rerun"; exit 5; }
  log "start $c"
  python3 eval_power.py --server $S --gguf models/$M.gguf --max_model_length $CTX $SX --parallel 1 --config_name $c \
    --max_samples $N --budget $B --idle $I >> logs/$c.log 2>&1
  rc=$?
  now=$(mode); n=$(nrec results/$c/MATH-500.jsonl)
  if [ $rc != 0 ]; then st="INVALID: eval_power exit $rc (logs/$c.log)"
  elif [ "$n" != "$N" ]; then st="INVALID: $n/$N records in results/$c/MATH-500.jsonl"
  elif [ "$now" != "$md" ]; then st="INVALID: mode changed during the run (now $now)"
  else st=ok; fi
  { echo "$st"; echo "records $n/$N"; date "+%F %T"; nvpmodel -q; } > results/sweep_$T.done
  log "done  $c: $st"
  [ "$st" = ok ] || exit 6
done
echo "finished $(date "+%F %T")" > results/sweep.done
log "sweep finished; switch back with: sudo nvpmodel -m 0   (MAXN_SUPER)"
# RESTORE (default MAXN_SUPER): wait until nvpmodel -q reports it, record it in results/power_mode_restored.txt
if [ -n "${RESTORE:-MAXN_SUPER}" ] && [ ! -e results/power_mode_restored.txt ]; then
  md=${RESTORE:-MAXN_SUPER}; deadline=$(( $(date +%s) + WAIT_H * 3600 ))
  until [ "$(mode)" = "$md" ]; do
    [ $(date +%s) -gt $deadline ] && { log "TIMEOUT waiting for mode $md"; exit 3; }
    sleep 60
  done
  { date "+%F %T"; nvpmodel -q; } > results/power_mode_restored.txt
  log "mode restored: $(mode)"
fi
