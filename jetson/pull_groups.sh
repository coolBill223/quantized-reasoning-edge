#!/bin/bash
# Host side: wait for results/group<G>.done on the Jetson (file, with timeout), then pull results/ idle/ logs/
# and grade every complete run. Writes results/host_group<G>.graded; logs to logs/pull_groups.log.
set -uo pipefail
cd "$(dirname "$0")"
J=bill@192.168.0.181; R='~/quantized-reasoning-edge/jetson'
PY=../.venv/bin/python
TIMEOUT_H=${TIMEOUT_H:-30}     # per group
mkdir -p results idle logs
exec >> logs/pull_groups.log 2>&1
log() { echo "=== $(date '+%F %T') $*"; }
pull() {
  rsync -a --exclude '*.partial' $J:$R/results/ results/ && rsync -a $J:$R/idle/ idle/ && rsync -a $J:$R/logs/ logs/jetson/
}
for g in ${GROUPS_TO_PULL:-1 2 3 4}; do
  [ -e results/host_group$g.graded ] && continue
  deadline=$(( $(date +%s) + TIMEOUT_H * 3600 ))
  until ssh -o ConnectTimeout=15 -o BatchMode=yes $J "test -e $R/results/group$g.done || test -e $R/results/queue.done" 2>/dev/null; do
    [ $(date +%s) -gt $deadline ] && { log "TIMEOUT waiting for group $g"; exit 2; }
    sleep 300
  done
  pull || { log "rsync failed for group $g"; exit 3; }
  [ -e results/group$g.done ] || { log "queue ended without group $g: $(cat results/queue.done 2>/dev/null)"; exit 4; }
  files=$(ls results/*/MATH-500.jsonl)
  if $PY grade.py $files --out results/summary.md > logs/grade_group$g.log 2>&1; then
    cp results/group$g.done results/host_group$g.graded; log "group $g pulled and graded: $(head -1 results/group$g.done)"
  else log "grading failed for group $g (logs/grade_group$g.log)"; exit 5; fi
done
log "all groups graded"
