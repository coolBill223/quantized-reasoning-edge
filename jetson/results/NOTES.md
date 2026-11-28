# Jetson queue notes

Device: Orin, NV Power Mode MAXN_SUPER (0), --parallel 1, N = 100 (MATH-500 idx 0–99), seed 42, 32k context.

## Q3_K_M 32k: run in two parts, Claude Code open for problems 64–100

- Problems 1–63 (idx 0–62): 2026-11-03 18:11 onward, then interrupted.
- Problems 64–100 (**idx 63–99**): resumed 2026-11-11 07:30:03, finished 10:55:50. **During this part a Claude Code
  session was open on the Jetson** (extra CPU/memory load, not part of the workload).
- Check: the medians for idx 0–62 vs 63–99 are gross 16.36 vs 16.30 W, net 9.67 vs 9.61 W, and decode 36.68 vs 36.32 ms/token.
  Q4_K_M 32k, which ran in one go without Claude Code, has the same split: 18.54 vs 18.48 W, net 11.86 vs 11.80 W.
  So there is no visible effect, but these problems are flagged.
- Wall clock for this run (184.7 h) spans the gap between the two parts, so summary.md shows the busy time
  instead (sum of latency_s, 8.19 h, marked †).
- The offline Q3_K_M force8k / force16k estimates are taken from this run's tegrastats. Their idx 63–99 inherit the same flag.

## Groups 2–3: budget forcing estimated offline (except Q4_K_M force8k)

Q4_K_M force8k ran online (group 2, 2026-11-11 10:55–14:02) and validated the offline method
(`jetson/scripts/offline_force.py`, comparison in `results_offline/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k-compare.json`):
- First 8192 tokens identical for all 19 problems over 8k (online text before the forced string = prefix of the 32k
  output, 8192 tokens on re-tokenization; idx 64: 8191 from a merge). All 81 shorter problems have identical outputs.
- Net energy per problem: offline vs online within ±2 % for 100/100 (max 1.49 %, idx 71; forced problems +0.5 % on
  average, unforced ±0.7 % run-to-run). Total net +0.20 %, gross +0.01 %. Accuracy 83.0 % both.
- Forced answers in the offline runs are generated on the workstation (RTX 5080, `scripts/generate_gguf.py --budget B
  --prefix_from <Jetson 32k run>`). For Q4_K_M force8k they differ from the Jetson's in 5 of 19 (idx 22, 41, 43, 64, 94).
  All 5 were wrong both ways, so accuracy is unchanged here. In general the answers are not bit-identical to an on-device run.

So the online runs of group 2 (Q3_K_M force8k) and group 3 (Q4_K_M, Q3_K_M force16k) were stopped 2026-11-11 14:13
(Q3_K_M force8k after 6/100, kept in Jetson `results_aborted/`). They are replaced by `results/<config>-offline/`,
estimated from the 32k runs. Those records have `offline: true`. Their t_start is the 32k run's, so summary.md shows `wall h` as –.
Group 4 (BF16 32k, BF16 force8k) runs online as planned.

## Power-mode sweep: Q4_K_M force8k at 10W / 15W / 25W / MAXN_SUPER

`power_sweep.sh` (15W, 25W by hand) and `auto_sweep.sh` (25W takeover → 10W → MAXN_SUPER, unattended). Same procedure
for every mode: switch with nvpmodel (reboot), settle 180 s, measure idle in that mode (llama-server loaded, 30 s + 120 s),
then 100 problems online, `--parallel 1`. Each mode ran within one boot (`auto_sweep.starts` boot_id; no unplanned reboots).

| mode | run | idle mW |
|---|---|---|
| 15W | 2026-11-12 17:53 – 11-13 01:09 | 6650 |
| 25W | 2026-11-24 18:48 – 11-25 01:05 | 6698 |
| 10W | 2026-11-25 01:15 – 09:00 | 5736 |
| MAXN_SUPER | 2026-11-25 09:10 – 12:15 (`force8k-MAXN_SUPER`) | 6699 |

- **Outputs depend on the GPU TPC mask, not only the seed.** `/etc/nvpmodel.conf` sets `TPC_PG_MASK` 240 for
  MAXN_SUPER / 25W / 40W and 252 for 10W / 15W (two more TPCs power-gated). Same binary (llama.cpp built 2026-11-03),
  seed 42, greedy: MAXN_SUPER = 25W (100/100 identical outputs) and 10W = 15W (100/100), but the two groups share 0/100
  (idx 0 diverges at character 56). Correctness differs on 12 problems, forced on 13: acc 83 % vs 85 %, mean tokens 3907
  vs 3704. Presumably the SM count changes CUDA kernel partitioning → different float rounding → different greedy path.
  So within a group the comparison is pure power mode; across groups accuracy / tokens / J/correct also contain this
  run-to-run text difference. Compare across groups per token (mJ/token) or on problems with matching lengths.
- **New vs old MAXN_SUPER agree.** `force8k-MAXN_SUPER` (this procedure) vs `force8k` (2026-11-11, queue_full.sh:
  no mode-switch settle, idle measured 2026-11-03, right after the Q3_K_M 32k run): outputs 100/100 identical,
  total net energy −0.09 % (net J/correct 1588 vs 1589), gross −0.24 %, time −0.74 %, per-problem net |diff| median
  0.12 %, max 0.75 %. The old number is reproducible despite the different conditions.
- **Gross and net rank the modes oppositely.** Net J/correct: 10W 1227 < 15W 1289 ≈ 25W 1293 < MAXN_SUPER 1588.
  Gross J/correct: MAXN_SUPER 2482 < 10W 3107 ≈ 25W 3120 < 15W 3337. Idle board power (5.7–6.7 W) is most of the
  draw at low modes, and the low modes run 2–2.5× longer, so on a board that stays on, MAXN_SUPER finishing fast is
  cheapest; low modes only win on the energy above idle.

## 7B Q4_K_M force8k: first attempt OOM, rerun with `--cache-ram 0`

- First attempt 2026-11-25 18:26–21:31 (MAXN_SUPER, 32k ctx): killed after 37/100 problems. The kernel OOM killer
  killed llama-server (anon RSS 7.7 GB + 6.8 GB swap; swap 7.8/7.8 GB full). tegrastats RAM rose steadily
  8.4 → 15.5 GB over the run. Results deleted, not resumed; logs kept on the Jetson in `logs/aborted_7b_oom/`.
- Cause: llama-server's host-memory prompt cache (`--cache-ram`, default 8192 MiB in this build). After every request
  the slot's KV state is copied into it. A/B on idx 0–2 (7B): default → llama-server RSS +121 MB after problem 1, +175 MB
  after problem 2 (≈ its ~3070 tokens × 56 KiB KV); `--cache-ram 0` → RSS 6836 → 6843 MB, flat. Outputs identical 3/3,
  latency and energy within 0.4 %. With 7B weights + 32k KV (~8.4 GB used at start), the 8 GiB cache cannot fit in 16 GB.
- Fix, llama-server arguments only: `common.py --cache_ram N` passes `--cache-ram N`; `power_sweep.sh` passes it to
  both measure_idle.py and eval_power.py when `CACHE_RAM` is set. The 7B rerun uses `CACHE_RAM=0`. Context stays 32k
  (8k would not fit 8192 + prompt + forced string + answer tokens; 32k KV is 1.75 GiB and matches the 1.5B runs).
- **1.5B runs are unchanged and unaffected.** They were all started without `--cache_ram` (the option did not exist;
  its default is still "not passed"), so they ran with the server default 8192 MiB, and future 1.5B runs do too unless
  `CACHE_RAM` is set. The cache only stores; it never served anything: eval_power sends `"cache_prompt": false`, and
  every problem is a different prompt, so `timings.cache_n` is 0 and `prompt_n == prompt_tokens` in all 900 records of
  the 9 online 1.5B runs. Its cost there was RAM (Q4_K_M MAXN_SUPER: 3.75 → 12.1 GB during the run, i.e. the 8 GiB cap)
  plus a KV copy per request, which the 7B A/B puts at noise level (≤ 0.4 %). Peak swap: 0 for the four force8k
  power-mode runs, 5 MB for the old Q4_K_M force8k, 164 / 248 MB for Q3_K_M / Q4_K_M 32k, 784 MB for BF16 force8k and
  2786 MB for BF16 32k (BF16 weights are 3.3 GiB). No visible effect even there: decode ms/token residual (vs context
  length) first vs second half of each run within 0.03 ms of ~55.8 ms (BF16), gross W 20.15 both halves.
- Rerun 2026-11-26 (fresh boot 09:32, MAXN_SUPER, SETTLE 180, idle 6.75 W measured with the 7B server loaded at
  `--cache-ram 0`): inference 09:39–16:55, 100/100 records, `cache_n` 0 throughout. llama-server RSS 6842 → 6897 MB
  over the whole run (sampled every 10 min), swap 0. Result: 91 % (vs 83 % for 1.5B Q4_K_M force8k MAXN_SUPER; 10
  problems only 7B solves, 2 only 1.5B, exact McNemar p = 0.039), 12.8 tok/s, 261 s/problem, 24.1 W gross, 4971 net / 6910 gross J/correct —
  3.1× / 2.8× the 1.5B at the same mode. Its idle (6.75 W) is within 0.05 W of the 1.5B MAXN_SUPER idle (6.70 W).

## 7B Q4_K_M 32k (no forcing) vs force8k, MAXN_SUPER (C1)

- Run 2026-11-26 18:11 – 2026-11-27 04:52, same boot as the force8k rerun (boot_id e1506a4c…), same server arguments
  (`--cache-ram 0`, ctx 32k, `--parallel 1`), `B=0 M=…7B-Q4_K_M CACHE_RAM=0 MODES=MAXN_SUPER SETTLE=180
  ./power_sweep.sh`. `power_sweep.sh` gained `B` (default 8192, old names unchanged; `B=0` → config `<model>-32k-<mode>`,
  idle measured fresh into `idle/<model>-32k-<mode>.json`): 6.72 W, vs 6.75 W before the force8k run. llama-server RSS
  6842 → 6901 MB over the run (every 30 min), swap 0.
- Pairing is exact: the 87 problems that finished within 8192 tokens have identical outputs in both runs, and for all
  13 forced problems the text before the forced string is a prefix of the 32k output.
- Result: 32k 92 % (3 truncated at 32k), force8k 91 %; McNemar on the 13 forced problems: forcing rescues 1 (idx 21,
  truncated at 32k), loses 2 (idx 17, 82), p = 1.0. Energy: net 7188 → 4971 J/correct (−31 %), gross 9973 → 6910
  (−31 %); mean tokens 4695 → 3293, wall 10.6 → 7.3 h. The 13 forced problems are 54 % of the 32k run's net energy.
- Same comparison for 1.5B Q4_K_M (old 32k vs old force8k, both MAXN_SUPER): 85 → 83 %, rescued 2 / lost 4
  (p = 0.69), 19 forced, net energy −41 %. So forcing at 8k is as effective for 7B: no significant accuracy change and
  about a third of the energy saved; the saving is smaller than for 1.5B because 7B overruns 8k less often (13 vs 19).

## 7B Q4_K_M force8k at 25W vs MAXN_SUPER (C2)

- Unattended (`auto_7b25.sh`, @reboot cron): after C1 was ok it ran `nvpmodel -m 3` at 2026-11-27 04:53. **No reboot
  happened**: MAXN_SUPER and 25W have the same TPC_PG_MASK (240), so the switch was applied live and boot_id stayed
  e1506a4c… — the same boot as the 7B force8k MAXN_SUPER rerun and C1. The 25W clocks and idle were checked before
  continuing (approved). Idle measured fresh in 25W: 6.69 W (std 0.01 W), vs 6.75 W for 7B MAXN_SUPER.
  Run 05:03:37 – 21:11:55 (16.1 h), `M=…7B-Q4_K_M CACHE_RAM=0 MODES=25W SETTLE=180 ./power_sweep.sh` (unchanged
  script), then `nvpmodel -m 0` (again live, no reboot), auto_7b25.done 21:17:38, @reboot line removed. llama-server
  RSS 6878–6896 MB over the run (every 30 min), swap 0.
- Outputs identical to 7B force8k MAXN_SUPER on all 100 problems (text, token counts, forced flag, finish reason,
  grading): 91 % in both, McNemar 0 / 0, p = 1.
- Energy, 25W vs MAXN_SUPER: s/problem 580.9 vs 261.4 (×2.22; 1.5B: ×2.04); mean gross power 13.5 vs 24.1 W;
  gross J/correct 8588 vs 6910 (+24.3 %), net 4319 vs 4971 (−13.1 %); gross mJ/token 2373 vs 1909, net 1193 vs 1374.
  Same pattern as 1.5B (gross +25.7 %, net −18.5 %): 25W is cheaper above idle but slower, so it loses once idle
  power counts (idle is 50 % of gross energy at 25W vs 28 % at MAXN_SUPER). The net saving is smaller for 7B
  because the slowdown is larger.
