#!/bin/bash
# Unattended C2: after C1 (7B Q4_K_M 32k, MAXN_SUPER) has finished ok, run 7B Q4_K_M force8k at 25W, then go back to
# MAXN_SUPER. Same guards as auto_sweep.sh; power_sweep.sh is run unchanged (a second invocation of the same file):
#   M=$M CACHE_RAM=0 MODES=25W SETTLE=180 ./power_sweep.sh   -> results/$M-force8k-25W/, idle/$M-25W.json,
#                                                                results/sweep_$M-25W.done
# Loop:
#   1. C1 = results/sweep_$M-32k-MAXN_SUPER.done. Missing and a power_sweep.sh runs -> wait for it. Missing and none
#      runs -> FAILED. Not "ok" -> FAILED without switching anything.
#   2. 25W not done: mode is 25W -> leftovers of a started run ($M-force8k-25W dir, idle/$M-25W.*, power_mode file)
#      -> FAILED (never resumed), else start power_sweep.sh and wait for its done file; mode is not 25W -> switch
#      (echo YES | sudo -n nvpmodel -m 3, reboots; @reboot cron starts this script again). Done not "ok" -> FAILED
#      (stays in 25W).
#   3. 25W done ok: mode is MAXN_SUPER -> results/auto_7b25.done, remove the @reboot line; else switch to MAXN_SUPER.
# At most $MAX_SWITCH switches per target mode (results/auto_7b25.switches); more -> FAILED. Each start of the 25W
# run is logged with its boot_id in results/auto_7b25.starts. FAILED writes results/auto_7b25.FAILED and removes the
# @reboot line. Never runs apt or touches packages; the only privileged command is sudo -n nvpmodel.
#   start now:  tmux new -d -s auto7b ./auto_7b25.sh      dry run: DRY_RUN=1 ./auto_7b25.sh
#   crontab:    @reboot sleep 60 && cd /home/bill/quantized-reasoning-edge/jetson && /usr/bin/tmux new -d -s auto7b ./auto_7b25.sh
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin   # cron PATH lacks /usr/sbin (nvpmodel)
cd "$(dirname "$0")"
M=DeepSeek-R1-Distill-Qwen-7B-Q4_K_M
C1=results/sweep_$M-32k-MAXN_SUPER.done
RUN=25W; HOME_MODE=MAXN_SUPER
DONE25=results/sweep_$M-$RUN.done
SETTLE=180
MAX_SWITCH=${MAX_SWITCH:-2}
CRON_TAG=auto_7b25.sh
DRY_RUN=${DRY_RUN:-0}         # 1: decide and print the plan, then exit (no switch / run / kill / crontab change)
mkdir -p logs results
[ "$DRY_RUN" = 1 ] || exec >> logs/auto_7b25.log 2>&1
exec 9> logs/auto_7b25.lock
flock -n 9 || { echo "=== $(date '+%F %T') another auto_7b25 is running; exit"; exit 0; }
log() { echo "=== $(date '+%F %T') $*"; }
mode() { nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: //p'; }
mode_id() { sed -n "s/^< POWER_MODEL ID=\([0-9]*\) NAME=$1 >.*/\1/p" /etc/nvpmodel.conf | head -1; }
uncron() { [ "$DRY_RUN" = 1 ] && { log "DRY: would remove @reboot line"; return; }; crontab -l 2>/dev/null | grep -v "$CRON_TAG" | crontab -; log "removed @reboot line; crontab now: $(crontab -l 2>/dev/null | wc -l) lines"; }
fail() { [ "$DRY_RUN" = 1 ] && { log "DRY: would FAIL: $*"; exit 1; }; { echo "$*"; date '+%F %T'; nvpmodel -q; } > results/auto_7b25.FAILED; log "FAILED: $*"; uncron; exit 1; }
PS_PAT='^/bin/bash \./power_sweep\.sh'
sweeping() { pgrep -f "$PS_PAT" > /dev/null; }
infer() { pgrep -a -x llama-server; pgrep -af '^python3 (eval_power|measure_idle)\.py'; }
leftovers() { ls -d results/$M-force8k-$RUN idle/$M-$RUN.* results/power_mode_$M-$RUN.txt 2>/dev/null | tr '\n' ' '; }
wait_file() {   # $1 done file: wait while some power_sweep.sh runs; it exits by itself after its done file
  until [ -e "$1" ]; do
    sweeping || { sleep 10; [ -e "$1" ] && break; fail "power_sweep.sh exited without $1 (see logs/power_sweep.log)"; }
    sleep 60
  done
  log "$1: $(head -1 "$1")"
  for _ in $(seq 30); do sweeping || break; sleep 10; done
  sweeping && { pkill -f "$PS_PAT"; sleep 5; }
  infer && fail "inference processes still alive after power_sweep.sh"
  return 0
}
switch() {   # $1 target mode
  local cur n; cur=$(mode)
  n=$(grep -cx "$1" results/auto_7b25.switches 2>/dev/null); n=${n:-0}
  [ "$n" -ge "$MAX_SWITCH" ] && fail "$1: $n switches already, mode still $cur"
  [ "$DRY_RUN" = 1 ] && { log "DRY: would switch $cur -> $1: echo YES | sudo -n nvpmodel -m $(mode_id $1) (attempt $((n+1))/$MAX_SWITCH)"; exit 0; }
  echo "$1" >> results/auto_7b25.switches; sync
  log "switch $cur -> $1 (id $(mode_id $1)), attempt $((n+1))/$MAX_SWITCH; expect reboot"
  echo YES | sudo -n nvpmodel -m "$(mode_id $1)"; log "nvpmodel -m returned $? (no reboot yet)"
  sleep 300   # a reboot kills us here; if none came, the loop re-checks the mode (and counts another attempt)
}

[ -e results/auto_7b25.FAILED ] && { log "auto_7b25.FAILED exists ($(head -1 results/auto_7b25.FAILED)); exit"; exit 1; }
[ -e results/auto_7b25.done ] && { log "already done"; uncron; exit 0; }
log "start: mode $(mode), boot_id $(cat /proc/sys/kernel/random/boot_id), uptime $(uptime -p)"
for md in $RUN $HOME_MODE; do [ -n "$(mode_id $md)" ] || fail "mode $md not in /etc/nvpmodel.conf"; done
[ -e models/$M.gguf ] || fail "models/$M.gguf missing"

while :; do
  cur=$(mode)
  [ "$DRY_RUN" = 1 ] && { log "DRY: mode()='$cur' (ids: $RUN=$(mode_id $RUN), $HOME_MODE=$(mode_id $HOME_MODE)); power_sweep running: $(sweeping && echo yes || echo no)"; pgrep -af "$PS_PAT"; infer; log "DRY: tool paths: nvpmodel=$(command -v nvpmodel) python3=$(command -v python3) tegrastats=$(command -v tegrastats) tmux=$(command -v tmux) HOME=$HOME PWD=$PWD; sudo -n nvpmodel -q: $(sudo -n nvpmodel -q 2>&1 | head -1)"; }
  # 1. C1
  if [ ! -e $C1 ]; then
    sweeping || fail "C1 ($C1) missing and no power_sweep.sh running"
    [ "$DRY_RUN" = 1 ] && { log "DRY: C1 running; would wait for $C1, then: ok -> switch $cur -> $RUN (id $(mode_id $RUN)); not ok -> FAIL"; exit 0; }
    log "waiting for C1: $C1"; wait_file $C1; continue
  fi
  [ "$(head -1 $C1)" = ok ] || fail "C1: $(head -1 $C1) (no mode switch)"
  # 2. 25W run
  if [ ! -e $DONE25 ]; then
    if sweeping; then
      [ "$DRY_RUN" = 1 ] && { log "DRY: a power_sweep.sh runs; would wait for $DONE25"; exit 0; }
      log "power_sweep.sh already running; waiting for $DONE25"; wait_file $DONE25; continue
    fi
    if [ "$cur" = "$RUN" ]; then
      left=$(leftovers)
      [ -n "$left" ] && fail "$RUN: leftovers of an interrupted run (unexpected reboot?), not resumed: $left-- delete them to rerun"
      [ "$DRY_RUN" = 1 ] && { log "DRY: would start M=$M CACHE_RAM=0 MODES=$RUN SETTLE=$SETTLE ./power_sweep.sh"; exit 0; }
      echo "$RUN boot_id=$(cat /proc/sys/kernel/random/boot_id) $(date '+%F %T')" >> results/auto_7b25.starts
      log "mode is $RUN; start M=$M CACHE_RAM=0 MODES=$RUN SETTLE=$SETTLE ./power_sweep.sh"
      M=$M CACHE_RAM=0 MODES=$RUN SETTLE=$SETTLE ./power_sweep.sh > /dev/null 2>&1 9>&- &   # logs to logs/power_sweep.log
      sleep 10; wait_file $DONE25; continue
    fi
    switch $RUN; continue
  fi
  [ "$(head -1 $DONE25)" = ok ] || fail "$RUN: $(head -1 $DONE25) (not rerun automatically; mode left at $cur)"
  # 3. back to MAXN_SUPER
  if [ "$cur" = "$HOME_MODE" ]; then
    [ "$DRY_RUN" = 1 ] && { log "DRY: would write results/auto_7b25.done and remove @reboot line"; exit 0; }
    { echo "done: C1 ok, $RUN ok, back in $HOME_MODE"; date '+%F %T'; cat /proc/sys/kernel/random/boot_id; nvpmodel -q; } > results/auto_7b25.done
    log "all done; mode $cur"; uncron; exit 0
  fi
  switch $HOME_MODE
done
