# Jetson queue notes

Device: Orin, NV Power Mode MAXN_SUPER (0), --parallel 1, N = 100 (MATH-500 idx 0–99), seed 42, 32k context.

## Q3_K_M 32k: run in two parts, Claude Code open for problems 64–100

- Problems 1–63 (idx 0–62): 2026-11-03 18:11 onward, then interrupted.
- Problems 64–100 (**idx 63–99**): resumed 2026-11-11 07:30:03, finished 10:55:50. **During this part a Claude Code
  session was open on the Jetson** (extra CPU/memory load, not part of the workload).
- Check: the medians for idx 0–62 vs 63–99 are gross 16.36 vs 16.30 W, net 9.67 vs 9.61 W, and decode 36.68 vs 36.32 ms/token.
  Q4_K_M 32k, which ran in one go without Claude Code, has the same split: 18.54 vs 18.48 W, net 11.86 vs 11.80 W.
  So there is no visible effect, but these problems are flagged.
- `wall h` in summary.md for this run (184.7 h) spans the gap between the two parts. It is not the run time.
  The run time is the sum of latency_s.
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
estimated from the 32k runs. Those records have `offline: true`. Their t_start is the 32k run's, so `wall h` is not meaningful.
Group 4 (BF16 32k, BF16 force8k) runs online as planned.
