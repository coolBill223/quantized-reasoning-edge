#!/bin/bash
# Unattended controller for the rest of the power-mode sweep: $SEQ in order (default 25W 10W MAXN_SUPER), each run as
#   MODES=<mode> SETTLE=180 ./power_sweep.sh   -> results/<Q4_K_M>-force8k-<mode>/, results/sweep_<mode>.done
# power_sweep.sh itself is not modified. Loop:
#   - skip modes whose results/sweep_<mode>.done says "ok"; a done file with anything else -> FAILED (no rerun);
#   - first unfinished mode: if a power_sweep.sh is already running (e.g. the 25W run started by hand), wait for its
#     done file; else if nvpmodel -q reports the mode, start power_sweep.sh for it and wait; else switch with
#     `echo YES | sudo -n nvpmodel -m <id>` (reboots; @reboot cron starts this script again);
#   - once sweep_<mode>.done exists, stop that power_sweep.sh (after the last mode it waits for MAXN_SUPER forever).
# A mode with no done file but leftovers of a started run (reboot / power loss mid-run) -> FAILED, never resumed.
# At most $MAX_SWITCH switches per mode (results/auto_sweep.switches); more -> FAILED. Failure writes
# results/auto_sweep.FAILED and removes the @reboot line; all done writes results/auto_sweep.done and removes it too.
# Never runs apt or touches packages; the only privileged command is sudo -n nvpmodel.
#   start now:  tmux new -d -s auto ./auto_sweep.sh      dry run: DRY_RUN=1 ./auto_sweep.sh
#   crontab:    @reboot sleep 60 && cd /home/bill/quantized-reasoning-edge/jetson && /usr/bin/tmux new -d -s auto ./auto_sweep.sh
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin   # cron PATH lacks /usr/sbin (nvpmodel)
cd "$(dirname "$0")"
SEQ=${SEQ:-25W 10W MAXN_SUPER}
SETTLE=180
MAX_SWITCH=${MAX_SWITCH:-2}
CRON_TAG=auto_sweep.sh
M=$(sed -n 's/^M=//p' power_sweep.sh)   # model name, same as power_sweep.sh (results/$M-force8k-<mode>, idle/$M-<mode>.*)
mkdir -p logs results
DRY_RUN=${DRY_RUN:-0}         # 1: decide and print the plan, then exit (no switch / run / kill / crontab change)
[ "$DRY_RUN" = 1 ] || exec >> logs/auto_sweep.log 2>&1
exec 9> logs/auto_sweep.lock
flock -n 9 || { echo "=== $(date '+%F %T') another auto_sweep is running; exit"; exit 0; }
log() { echo "=== $(date '+%F %T') $*"; }
mode() { nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: //p'; }
mode_id() { sed -n "s/^< POWER_MODEL ID=\([0-9]*\) NAME=$1 >.*/\1/p" /etc/nvpmodel.conf | head -1; }
uncron() { [ "$DRY_RUN" = 1 ] && { log "DRY: would remove @reboot line"; return; }; crontab -l 2>/dev/null | grep -v "$CRON_TAG" | crontab -; log "removed @reboot line; crontab now: $(crontab -l 2>/dev/null | wc -l) lines"; }
fail() { [ "$DRY_RUN" = 1 ] && { log "DRY: would FAIL: $*"; exit 1; }; { echo "$*"; date '+%F %T'; nvpmodel -q; } > results/auto_sweep.FAILED; log "FAILED: $*"; uncron; exit 1; }
PS_PAT='^/bin/bash \./power_sweep\.sh'   # the running script itself, not editors / tail / ssh command lines
sweeping() { pgrep -f "$PS_PAT" > /dev/null; }
infer() { pgrep -a -x llama-server; pgrep -af '^python3 (eval_power|measure_idle)\.py'; }
stop_sweep() {   # power_sweep.sh after its done file: only waiting for RESTORE now
  sleep 30; tmux kill-session -t sweep 2>/dev/null; pkill -f "$PS_PAT"; sleep 5
  infer && fail "inference processes still alive after stopping power_sweep"
  return 0
}
leftovers() {   # $1 mode: files a started run leaves behind (an unfinished run must not be resumed)
  ls -d results/$M-force8k-$1 idle/$M-$1.* results/power_mode_$1.txt 2>/dev/null | tr '\n' ' '
}
wait_done() {   # $1 mode: wait for results/sweep_$1.done while some power_sweep.sh runs
  until [ -e results/sweep_$1.done ]; do
    sweeping || { sleep 10; [ -e results/sweep_$1.done ] && break; fail "power_sweep.sh exited without results/sweep_$1.done (see logs/power_sweep.log)"; }
    sleep 60
  done
  log "sweep_$1.done: $(head -1 results/sweep_$1.done)"; stop_sweep
}

[ -e results/auto_sweep.FAILED ] && { log "auto_sweep.FAILED exists ($(head -1 results/auto_sweep.FAILED)); exit"; exit 1; }
[ -e results/auto_sweep.done ] && { log "already done"; uncron; exit 0; }
log "start: SEQ=$SEQ, mode $(mode), uptime $(uptime -p)"
[ -n "$M" ] || fail "no M= in power_sweep.sh"
for md in $SEQ; do [ -n "$(mode_id $md)" ] || fail "mode $md not in /etc/nvpmodel.conf"; done

while :; do
  next=
  for md in $SEQ; do
    f=results/sweep_$md.done
    if [ -e $f ]; then
      [ "$(head -1 $f)" = ok ] || fail "$md: $(head -1 $f) (not rerun automatically)"
    else next=$md; break; fi
  done
  if [ -z "$next" ]; then
    { echo "all done: $SEQ"; date '+%F %T'; nvpmodel -q; } > results/auto_sweep.done
    log "all modes done; staying in $(mode)"; uncron; exit 0
  fi
  cur=$(mode)
  if [ "$DRY_RUN" = 1 ]; then
    i=0; for md in $SEQ; do [ "$md" = "$next" ] && break; i=$((i+1)); done
    after=$(echo $SEQ | cut -d' ' -f$((i+2))); after=${after:-<none: write auto_sweep.done, remove @reboot line>}
    log "DRY: mode()='$cur', next unfinished=$next (id $(mode_id $next)), power_sweep running: $(sweeping && echo yes || echo no)"
    log "DRY: running sweep / inference processes:"; pgrep -af "$PS_PAT"; infer
    if sweeping; then log "DRY: would wait for results/sweep_$next.done, stop that power_sweep.sh, then go to: $after (id $(mode_id ${after%% *}))"
    elif [ "$cur" = "$next" ] && [ -n "$(leftovers $next)" ]; then log "DRY: would FAIL: leftovers of an interrupted $next run: $(leftovers $next)"
    elif [ "$cur" = "$next" ]; then log "DRY: would start MODES=$next SETTLE=$SETTLE ./power_sweep.sh"
    else log "DRY: would switch: echo YES | sudo -n nvpmodel -m $(mode_id $next)"; fi
    log "DRY: tool paths: nvpmodel=$(command -v nvpmodel) python3=$(command -v python3) tegrastats=$(command -v tegrastats) tmux=$(command -v tmux) HOME=$HOME PWD=$PWD"
    log "DRY: sudo -n nvpmodel -q: $(sudo -n nvpmodel -q 2>&1 | head -1)"
    exit 0
  fi
  if sweeping; then
    log "power_sweep.sh already running (mode $cur); waiting for sweep_$next.done"
    wait_done $next
  elif [ "$cur" = "$next" ]; then
    # no done file but files from a started run: it was interrupted (reboot / power loss). Its energy, idle and thermal
    # state belong to another boot, so never resume it: stop, and let a human delete these files to rerun the mode.
    left=$(leftovers $next)
    [ -n "$left" ] && fail "$next: leftovers of an interrupted run (unexpected reboot?), not resumed: $left-- delete them to rerun $next from scratch"
    echo "$next boot_id=$(cat /proc/sys/kernel/random/boot_id) $(date '+%F %T')" >> results/auto_sweep.starts
    log "mode is $next; start power_sweep.sh MODES=$next SETTLE=$SETTLE"
    MODES=$next SETTLE=$SETTLE ./power_sweep.sh > /dev/null 2>&1 9>&- &   # logs itself to logs/power_sweep.log
    sleep 10; wait_done $next
  else
    n=$(grep -cx "$next" results/auto_sweep.switches 2>/dev/null); n=${n:-0}
    [ "$n" -ge "$MAX_SWITCH" ] && fail "$next: $n switches already, mode still $cur"
    echo "$next" >> results/auto_sweep.switches; sync
    log "switch $cur -> $next (id $(mode_id $next)), attempt $((n+1))/$MAX_SWITCH; expect reboot"
    echo YES | sudo -n nvpmodel -m "$(mode_id $next)"; log "nvpmodel -m returned $? (no reboot yet)"
    sleep 300   # a reboot kills us here; if none came, the loop re-checks the mode (and counts another attempt)
  fi
done
