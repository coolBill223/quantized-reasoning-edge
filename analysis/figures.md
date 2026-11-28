# Figures

All figures are in `analysis/fig/` as PDF (for LaTeX, fonts embedded as TrueType) and PNG (300 dpi). Style:
`analysis/style.py` — 8 pt serif (STIX, Times-like), single-column figures 3.5 in wide, two-panel figures 7.16 in
(IEEE `figure*`); one fixed colour per entity in every figure (BF16 / W4 / W3 = blue / orange / aqua; MAXN_SUPER /
25W / 15W / 10W = blue / orange / aqua / yellow; 1.5B / 7B = orange / violet). Scripts only read result files; rerun
with `.venv-analysis/bin/python analysis/<script>.py` (the analysis venv has matplotlib 3.9.2, numpy 2.1.3, scipy 1.14.1).
The bootstrap table is `analysis/main_table.md` (`bootstrap.py`).

## fig_power_modes — power over one problem in four power modes (single column; `fig_power.py`)

Module input power (VDD_IN, 1 s moving average) of the Jetson Orin NX while 1.5B Q4_K_M with 8k forcing solves
MATH-500 idx 11 in each nvpmodel mode (5295 tokens in MAXN_SUPER and 25W, 5276 in 15W and 10W); dashed lines are the
idle power measured in that mode. Power is flat within a problem, so energy is set by time × (power − idle): MAXN_SUPER
draws 18.5 W for 148 s, 10W 9.5 W for 392 s, and since idle is 6.7 W (5.7 W at 10W), the slow modes spend a smaller
share of their power above idle — the reason they win on net energy and lose on gross energy.

## fig_power_models — 1.5B vs 7B on the same problem (single column; `fig_power.py`)

VDD_IN power for MATH-500 idx 78 with 1.5B and 7B Q4_K_M (8k forcing, MAXN_SUPER), chosen because both wrote almost
the same number of tokens (2922 vs 2871). The 7B model draws 24.1 W instead of 18.5 W and decodes 2.8× slower, so the
same-length answer costs 5.4 kJ instead of 1.5 kJ (3.6×).

## fig_energy_tokens — net energy vs generated tokens (two-panel, page width; `fig_energy_tokens.py`)

Net energy of every problem against its generated tokens for the 32k runs on the Jetson (MAXN_SUPER, 100 problems
each), with least-squares lines: (a) the three 1.5B precisions, (b) 1.5B vs 7B Q4_K_M. Energy is almost exactly
proportional to tokens (R² ≥ 0.997; BF16 823, Q4_K_M 391, Q3_K_M 418, 7B Q4_K_M 1482 mJ/token), but a quadratic fit
shows the marginal cost rising with length, from 331 to 461 mJ/token between 2k and 30k tokens for Q4_K_M (+39 %;
BF16 +17 %, Q3_K_M +36 %, 7B +19 %) as attention over the growing KV cache slows each step — so the long, truncated
generations are also the most expensive per token (`analysis/energy_tokens.md`).

## fig_truncation — quantized models fail mostly by not stopping (two-panel, page width; `fig_truncation.py`)

RTX 5080 reproduction (vLLM, MATH-500 all 500, seeds 42–44, 32k cap; mean ± std over seeds). (a) Share of problems
that hit the 32k cap: 3.6 % for BF16, 5–6 % at 4 bits, 12.6 % for GPTQ-W3 and 57.5 % for AWQ-W3. (b) Accuracy gap to
BF16 over all problems vs over the problems both models finished (paired, same seed): restricting to finished
problems shrinks the gap from −1.6 to −0.7 pp (GPTQ-W4), −10.6 to −6.2 pp (GPTQ-W3) and −40.4 to −17.9 pp (AWQ-W3), so
roughly half or more of the 3-bit loss is runaway generation; AWQ-W4 (−2.5 vs −2.2 pp) is the exception, and the 3-bit
models still lose accuracy on problems they do finish (`analysis/truncation.md`).

## fig_pareto — accuracy vs estimated Jetson energy under budget forcing (two-panel, page width; `budget_sweep.py`)

MATH-500 accuracy (RTX 5080, vLLM, all 500 problems, seed 42) against the estimated Jetson energy per correct answer
(net in (a), gross in (b)) for budget forcing at 2k–16k tokens and the unforced 32k run (hollow marker), one line per
precision. GPTQ-W4 at 6k–8k reaches the 32k accuracy (83–84 %) at 1.4–1.6 kJ net instead of 2.7 kJ and dominates BF16
everywhere below BF16's best point (16k, 85.2 % at 4.4 kJ); for GPTQ-W3 forcing even raises accuracy (73.6 → 77.8 % at
8k) because it cuts off the runaway generations, while 2k costs 8–13 pp for every precision. Energies are model
estimates from the Jetson's 32k runs applied to the vLLM token counts (GPTQ-W4 → Q4_K_M, GPTQ-W3 → Q3_K_M), not
measurements; error sources in `results/budget_sweep.md`.
