# Notes

## Final results index (for the report)

All numbers come from the files below; scripts in parentheses regenerate them. Jetson = Orin NX 16 GB, llama.cpp
GGUF, MATH-500 idx 0–99, seed 42; 5080 = RTX 5080 workstation, vLLM unless "GGUF".

**Tables**

| what | file |
|---|---|
| Jetson main table: acc, net/gross J/correct with bootstrap 95 % CIs; 17 paired comparisons | `analysis/main_table.md` (`analysis/bootstrap.py`) |
| Jetson raw summary: tokens, s/problem, wall h, W, mJ/token per run; McNemar pairs | `jetson/results/summary.md` (`jetson/grade.py`) |
| Jetson run notes: offline forcing validation, power-mode sweep, 7B, C1, C2 | `jetson/results/NOTES.md` |
| Budget-forcing sweep (5080, 500 problems) with estimated Jetson energy; model validation and error sources | `results/budget_sweep.md` (`analysis/budget_sweep.py`) |
| Full reproduction, 5080 vLLM: BF16 / AWQ / GPTQ W4/W3, MATH-500 500 + GSM8K 100, 3 seeds | `results/full.md`, `results/full.csv`, `results/full_per_seed.csv` |
| GGUF bridge (5080 llama.cpp vs vLLM): BF16 / Q8_0 / Q4_K_M / Q3_K_M | `results/gguf.md` |
| Budget forcing vs truncation, GGUF, 3 seeds | `results/forcing_seeds.md` (per seed: `results/forcing.md`, `forcing_seed43.md`, `forcing_seed44.md`) |
| 7B vs 1.5B, GGUF, 5080 | `results/7b.md` |
| Energy vs tokens: slopes, R², marginal cost by length | `analysis/energy_tokens.md` (`analysis/fig_energy_tokens.py`) |
| Truncation: gap to BF16 on all vs both-finished problems | `analysis/truncation.md` (`analysis/fig_truncation.py`) |
| Negative / side results: logit penalty, forcing on top of the penalty runs, answer-convergence stopping | `results/penalty_seeds.md`, `results/forcing_nospace_seed4{2,3,4}.md`, `results/convergence.md` |
| Offline token-cap simulation (truncation, no forcing) | `results/budget.md`, `results/gguf_budget.md` |

**Figures** (`analysis/fig/`, PDF + PNG each; captions in `analysis/figures.md`)

| figure | file | script |
|---|---|---|
| Power over one problem in four power modes (1.5B Q4_K_M force8k, idx 11) | `analysis/fig/fig_power_modes.{pdf,png}` | `analysis/fig_power.py` |
| 1.5B vs 7B power on the same problem (idx 78) | `analysis/fig/fig_power_models.{pdf,png}` | `analysis/fig_power.py` |
| Net energy vs generated tokens, Jetson 32k runs | `analysis/fig/fig_energy_tokens.{pdf,png}` | `analysis/fig_energy_tokens.py` |
| Truncation rate and accuracy gap (5080 reproduction) | `analysis/fig/fig_truncation.{pdf,png}` | `analysis/fig_truncation.py` |
| Accuracy vs estimated Jetson energy under budget forcing (Pareto) | `analysis/fig/fig_pareto.{pdf,png}` | `analysis/budget_sweep.py` |

Not for the report: `results/analysis.md`, `results/pilot.csv` (pilot, superseded by full.md),
`results/gguf_bf16_q8.md` (interim), `results/forcing_dryrun.md` (dry run),
`results/penalty.md` / `penalty_seed4*.md` (per seed; use penalty_seeds.md), `results/budget.svg` /
`gguf_budget.svg` (old figures; the paper figures are in analysis/fig/).

## 2026-11-27 — Budget-forcing sweep on vLLM (5080) with estimated Jetson energy; paper analysis and figures

**Sweep** (`configs/budget_sweep.yaml`, `results/budget_sweep.md`, `analysis/fig/fig_pareto.*`). BF16, GPTQ-W4,
GPTQ-W3 × B = 2k/4k/6k/8k/16k, MATH-500 500, seed 42, same forcing as the GGUF runs: the first B tokens of the vLLM
32k run (`results/full/seed42/<base>`, reused as the no-forcing control) + `\n</think>\n\nThe final answer is \boxed{`
+ ≤ 64 tokens up to the closing brace. `scripts/generate.py` gained `--budget/--prefix_from/--answer_tokens`
(mirrors generate_gguf.py; unforced problems are copied from the base run and regraded, only forced continuations go
to the GPU). No vLLM forcing existed before, so all 15 combinations ran (2026-11-27 08:48–09:04, 16 min); the GGUF
forcing accuracies (results/forcing.md) are listed beside them as a cross-check only. Smoke check on 20 problems
first: 14/14 forced continuations closed `\boxed{}`, the 6 unforced records identical to the base run.
2483 of the 2485 forced continuations closed the box (bf16 16k 42/43, gptq-w3 6k 155/156).

| B | BF16 acc / est. net J/correct | GPTQ-W4 (Q4_K_M) | GPTQ-W3 (Q3_K_M) |
|---|---|---|---|
| 2k | 71.8 / 1988 | 71.0 / 875 | 71.2 / 928 |
| 4k | 80.2 / 2684 | 79.4 / 1211 | 74.8 / 1406 |
| 6k | 83.2 / 3146 | 83.0 / 1416 | 76.0 / 1737 |
| 8k | 83.6 / 3539 | 84.0 / 1596 | 77.8 / 1977 |
| 16k | 85.2 / 4443 | 83.8 / 2102 | 75.8 / 2905 |
| 32k (none) | 84.8 / 5384 | 84.0 / 2685 | 73.6 / 4468 |

- W4 at 8k keeps the 32k accuracy at −41 % estimated net energy; W3 gains 4 pp from forcing at 8k; 2k is too short
  for every precision. Single seed: the 95 % CIs of neighbouring budgets overlap (± ~3.5 pp).
- **Energy is an estimate** (`analysis/energy_model.py`): per-token gross energy and time per 1024-token position bin
  from the Jetson MAXN_SUPER 32k runs of BF16 / Q4_K_M / Q3_K_M (cost rises with position, Q4_K_M 506 → 721 mJ/token
  from bin 0 to bin 31), plus the forced answer's re-prefill as in offline_force.py. Validated on the Jetson's own runs:
  totals within 0.03 % (32k, in-sample) and +0.2–0.3 % (online BF16 / Q4_K_M force8k, out of sample), per problem
  ≤ 3.1 %. The unquantified error is the mapping itself: vLLM GPTQ token counts priced at llama.cpp GGUF per-token cost.

**Analysis for the paper** (`analysis/`, read-only on results; separate venv `.venv-analysis` with matplotlib so the
vLLM `.venv` stays untouched while runs use it):
- `main_table.md` (`bootstrap.py`): every Jetson run with bootstrap 95 % CIs (10 000 resamples over the 100 problems)
  on accuracy and net / gross J/correct, and 17 paired comparisons (McNemar + paired-bootstrap CI / p). The CIs cover
  problem sampling only; the MAXN_SUPER repeat (−0.1 % net) bounds run-to-run noise.
- `figures.md`: captions for fig_power_modes, fig_power_models, fig_energy_tokens (+ `energy_tokens.md`: energy ∝
  tokens, R² ≥ 0.997, marginal cost +17–39 % from 2k to 30k tokens), fig_truncation (+ `truncation.md`: on problems
  both finished, the gap to BF16 shrinks from −10.6 to −6.2 pp for GPTQ-W3 and −40.4 to −17.9 pp for AWQ-W3) and
  fig_pareto. Style: IEEE (3.5 in / 7.16 in, 8 pt serif), fixed colours per entity, PDF + PNG.
- C2 (7B Q4_K_M force8k at 25W, 2026-11-27 05:03–21:12) added to main_table.md and jetson/results/summary.md:
  outputs identical to MAXN_SUPER, net J/correct −13.1 %, gross +24.3 % (jetson/results/NOTES.md).

## 2026-11-11 — Jetson Orin NX: offline budget forcing validated on Q4_K_M force8k

Jetson Orin NX 16 GB (reComputer Super), MAXN_SUPER, `--parallel 1`, MATH-500 idx 0–99, seed 42.
`jetson/scripts/offline_force.py` estimates a `--budget B` run from the 32k run of the same model:
- problems that finish within B tokens: the 32k record as it is;
- longer problems: the first B tokens of the 32k run, with energy from the tegrastats integral of the 32k run up to
  t_start + prompt_ms + decode time to B. The decode time comes from ms/token = a + b·pos, a least-squares fit over the run.
  The forced part (re-prefill of prompt + B + force ids at the run's mean prefill speed, then k answer tokens) is
  charged at the mean power of that window;
- the forced answer and k come from the workstation: `scripts/generate_gguf.py --budget B --prefix_from <Jetson 32k run>` (RTX 5080).

**Check against the online Q4_K_M force8k run** (`jetson/results_offline/…-Q4_K_M-force8k-compare.json`).
The method was fixed before the online run finished: the smoke version, generalized to B and to unforced problems.
- **First 8k tokens identical: 19/19** problems over 8k. The online text before the forced string is a prefix of
  the 32k output and re-tokenizes to 8192 tokens; idx 64 gives 8191, a merge at the cut. The 81 shorter problems have
  **outputs identical** to the 32k run: same seed, and the Jetson is deterministic.
- **Total net energy: +0.20 %** (offline 132.2 kJ vs online 131.9 kJ), gross +0.01 %.
- **Per problem, net: 100/100 within ±2 %.** Max 1.49 % (idx 71), mean |err| 0.23 %, only 2 problems over 1 %.
  - Forced (19): +0.49 % ± 0.40, max +1.49 %, all ≥ −0.18 %.
    The bias comes from the prefill term: the online forced part took 4.73 s (4.56–5.33), but the model gives about
    7.4 s, because an 8.3k re-prefill runs well above the short-prompt prefill speed of 1133 tok/s.
  - Unforced (81): −0.02 % ± 0.20, max |0.73 %|. This is run-to-run noise of identical generations.
- Latency: mean −0.58 %, max |2.2 %|. k (answer tokens) equal in 16/19.
- Accuracy 83.0 % both ways. The workstation's forced answers differ from the Jetson's in 5/19 (idx 22, 41, 43, 64, 94),
  all wrong either way, so the answer tokens after the forced string are not device-identical.

Consequence: Q3_K_M force8k and Q4_K_M / Q3_K_M force16k are offline (`jetson/results/<config>-offline/`). The online
Q3_K_M force8k was stopped after 6/100. **16k is not validated**: the prefill overestimate grows with B, so expect
roughly +0.5–1 % on forced problems there. BF16 32k / force8k run online.
Q3_K_M 32k idx 63–99 ran with a Claude Code session open on the Jetson. It has no visible effect on power or decode
speed (`jetson/results/NOTES.md`), but it is flagged, and so are the offline Q3_K_M estimates built on it.

## 2026-11-02 — Answer-convergence early stopping (offline), 7B GGUF, Jetson package

**Convergence stopping** (`scripts/convergence.py`, `convergence_report.py`, `results/convergence.md`), offline
on the 32k GGUF runs, bf16 / q4_k_m / q3_k_m × seeds 42–44: stop where one answer has been stated k+1 times in
the thinking (first + k repeats), output it at the cost of the forced answer string. Intermediate answers are
not boxed (`\boxed` in the thinking is almost only the final one just before `</think>`), so "an answer
appears" needs a text detector:
- *strict* (`\boxed{}`, "answer is …"): fires on only 22–27 % of problems (k=2), late (85–92 % into the
  thinking), saves 5–10 % of tokens for −0.2 to −0.9 pp. Capped by forcing it saves 2–6 % over forcing alone
  for −0.2 to −1.0 pp.
- *broad* (also "So/Therefore/Thus … is/= …"): fires on 65–74 %, saves ~50 % of tokens, but the stopped answer
  agrees with the final one only ~50 % of the time: −19 to −20 pp (k=2), −12 to −14 pp (k=3).
- Budget forcing at 8k dominates both: +0.1 to −0.8 pp for −32 to −41 % tokens. Text-level convergence is
  either too late (strict) or catches intermediate results (broad); a probe that asks the model for its
  current answer would be needed to do better.

**7B** (`scripts/queue_7b.sh`, `size_report.py` → `results/7b.md`): DeepSeek-R1-Distill-Qwen-7B GGUF Q4_K_M
and Q8_0, MATH-500 first 200, seed 42, 32k, same server and sampling as 1.5B; 5 / 3 slots (f16 KV is 1.75 GiB
per 32k slot for 7B). Same tokenizer and chat template as 1.5B (byte-identical files).
`scripts/gguf_convert.sh` now takes the model dir and quant list as arguments.

**Jetson package** (`jetson/`, see its README): llama.cpp 0ec4027 for sm_87, GGUF manifest with sha256,
prompts pre-tokenized on the workstation (no tokenizer or datasets on the device; same token ids), per-problem
energy from tegrastats integrated over each problem's start–end, idle measured separately and subtracted,
budget forcing with the forced continuation streamed and cut when the `\boxed{` closes. Dry-run on the
workstation with `fake_tegrastats.py` (CPU server): flow, forcing cut, energy integral and grading work.

## 2026-11-01 — Overthinking-marker logit penalty (Lotfi et al., arXiv:2606.00206) on llama.cpp GGUF, MATH-500 (500), seed 42

Method from the paper's LaTeX source: at every step subtract a fixed λ from the logits of 50 curated
"overthinking markers" (all with a leading space: " Wait", " But", " perhaps", " maybe", " Alternatively",
" wrong", ...; full list in `scripts/markers.py`). There is no single λ: the paper sweeps
λ ∈ {0.5, 0.7, 1.0, 1.5, 2.0, 2.6, 3.0, 4.0} and reports the best λ per configuration (picked on the test set).
Reported for 1.5B on MATH-500: BF16 85.6 → 85.8 (5.2k → 4.5k tokens), AWQ-W3 47.0 → 61.2 (23.4k → 12.9k).

Ours: `llama-server` `logit_bias = −λ` on those token ids (llama.cpp adds it to the logits before temperature
and top-p, matching the paper's equation). Everything else is as in the GGUF runs, which serve as the paired
no-penalty baseline (same seed and problems). In Qwen's tokenizer " recheck" is two tokens, so it is skipped
(49 ids). `configs/penalty.yaml`, `scripts/penalty_report.py` → `results/penalty.md`. Wall time 8.1 h for 5 runs.

| config | acc | Δ acc (gained/lost) | truncated | Fisher p | untruncated Δ acc (paired) | length ratio (geo) | markers / 1k tok, paper list / no-space forms |
|---|---|---|---|---|---|---|---|
| Q3_K_M | 80.2 | – | 9.0% (45) | – | – | – | 12.1 / 12.2 |
| Q3_K_M λ=1 | 81.0 | +0.8 (38/34) | 9.6% (48) | 0.83 | +3.1 | 0.90 | 4.7 / 11.4 |
| Q3_K_M λ=2 | 80.2 | 0.0 (36/36) | 7.4% (37) | 0.42 | −0.9 | 0.85 | 2.6 / 12.8 |
| Q3_K_M λ=4 | 80.0 | −0.2 (33/34) | 7.0% (35) | 0.29 | +0.2 | 0.83 | 0.6 / 12.4 |
| Q3_K_M λ=2, + no-space forms | 79.6 | −0.6 (39/42) | **2.8% (14)** | 4e−5 | −2.5 | **0.58** | 2.0 / 1.7 |
| BF16 | 85.0 | – | 2.8% (14) | – | – | – | 12.6 / 10.5 |
| BF16 λ=2 | 82.8 | −2.2 (21/32, p = 0.17) | 2.4% (12) | 0.84 | −1.7 | 0.90 | 2.6 / 9.0 |

- **The paper's penalty, as specified, shortens outputs by 10–17%, in line with its 12–23%, and leaves
  accuracy unchanged** (every Δ within McNemar noise). **It does not fix Q3_K_M's truncation:** 9.0% → 7.0–9.6%,
  none of it significant. The truncated sets churn rather than shrink (λ=2: 30 problems no longer truncated,
  22 newly truncated).
- **Why: the markers that matter most are not on the list.** R1 opens a new reasoning branch at the start of a
  paragraph, `\n\nWait,`, `\n\nBut`, `\n\nAlternatively`, and those are the no-space token ids. The paper lists
  only the leading-space forms. With λ=4 the listed markers almost vanish (12.1 → 0.6 per 1k tokens), yet the
  no-space forms stay at about 12 per 1k and truncation barely moves.
- **Adding the 7 capitalized no-space forms** (Wait, But, Alternatively, However, Instead, Hmm, Or) is our
  extension. At λ=2 it brings Q3_K_M's truncation down to BF16's level (2.8%) and cuts length by 42%, for
  −0.6 pp accuracy (not significant). The paired untruncated accuracy drops 2.5 pp, though, so part of the
  suppressed backtracking was useful. That makes it a length/accuracy trade-off rather than a free win.
- BF16 λ=2: −2.2 pp, not significant, but the opposite sign to the paper's +0.2. One seed cannot settle this.
- The paper's best-λ-per-config selection on the test set flatters its numbers. Across our λ sweep, accuracy
  differences stay within ±1 pp, i.e. within noise.
- Next: λ sweep and more seeds for the no-space variant; check whether the paper's code actually used
  leading-space ids only (its token table says so explicitly).

## 2026-10-31 — GGUF bridge: llama.cpp BF16 / Q8_0 / Q4_K_M / Q3_K_M, MATH-500 (500), seed 42

llama.cpp 0ec4027 built with CUDA 13.0 (sm_120). GGUFs from `convert_hf_to_gguf.py` + `llama-quantize`, **no imatrix**.
`llama-server`, 12 slots × 32768 context (`--no-kv-unified --no-context-shift`, f16 KV, flash attention);
requests send the HF-templated prompt token ids (no extra BOS), sampler chain temperature → top_p only
(T=0.6, top_p=0.95, top_k/min_p/penalties off), seed 42, `n_predict = 32768 − prompt_len`. Graded with the
same `grade()`; `scripts/generate_gguf.py`, `configs/gguf.yaml`. Wall time ≈ 7.4 h (CPU sampling bound,
≈ 600 tok/s total). Full table: `results/gguf.md` (interim BF16/Q8_0 report: `results/gguf_bf16_q8.md`).
File sizes: BF16 3.56 GB, Q8_0 1.89 GB, Q4_K_M 1.12 GB, Q3_K_M 0.92 GB (K-quants keep some tensors at
higher precision, so Q3_K_M is ≈ 4.2 bpw overall and is not an apples-to-apples match for W3g128).

### llama.cpp BF16 ≈ vLLM BF16: no framework effect

| | vLLM s42 | vLLM 3 seeds | llama.cpp BF16 |
|---|---|---|---|
| accuracy | 84.8 | 85.0 ± 1.3 | 85.0 |
| truncated | 20 (4.0%) | 54/1500 (3.6%) | 14 (2.8%), Fisher p = 0.48 vs pooled |
| median / mean tokens | 2812 / 5809 | 2827 ± 50 | 2825 / 6037 |

Per-problem correctness agreement with vLLM s42/s43/s44 is 89.8/86.4/87.4%, versus 86.2–86.8% between
vLLM seeds; discordant pairs are symmetric (McNemar p ≥ 0.45). Mean log-length vs the 3-seed vLLM mean is
+0.020 ± 0.025. Prompt ids are identical, EOS is counted the same way (output_tokens = retokenized text + 1
in both), and truncated samples stop at exactly prompt + output = 32768. The two frameworks differ only in
RNG stream, so samples are not token-identical and only distributions can be compared. Only 4 of the
14/20 truncated problems coincide, so which problems get truncated is mostly chance.

### Quantized GGUF vs llama.cpp BF16 (same framework)

| config | acc | Δ acc (McNemar) | truncated | Fisher p vs gguf-bf16 | both-correct length ratio (geo ± SE) | untruncated Δ acc (paired) |
|---|---|---|---|---|---|---|
| Q8_0 | 84.2 | −0.8 (29/25, p = 0.68) | 20 (4.0%) | 0.38 | 1.01 ± 0.03 | +0.6 |
| Q4_K_M | 84.0 | −1.0 (29/24, p = 0.58) | 23 (4.6%) | 0.18 | 1.09 ± 0.03 | −0.6 |
| Q3_K_M | 80.2 | −4.8 (46/22, p = 0.005) | 45 (9.0%) | 4e−5 | 1.14 ± 0.03 | −3.4 |

For reference, vLLM truncation per seed: AWQ-W4 25/31/22, GPTQ-W4 27/35/30, GPTQ-W3 66/54/69,
AWQ-W3 293/261/308 (BF16 20/17/17).

- **Q4_K_M looks like W4.** Truncation rises from 2.8% to 4.6%, about the same as AWQ/GPTQ-W4 (5–7%), but
  with one seed that is not significant (p = 0.18; the W4 rise needed 3 seeds to reach p < 0.05). The excess
  tokens over BF16 all come from truncated samples (tail share ≈ 100%), just as for GPTQ-W4. Problems both
  answer correctly are also ~9% longer (≈ 3 SE), which is closer to AWQ-W4 (1.14) than to GPTQ-W4 (1.00).
- **Q3_K_M shows a W3-style rise in truncation**, clearly significant: 9% (3.2× BF16) and −4.8 pp accuracy,
  again with the excess tokens all in the tail. That is between GPTQ-W3 (13%, −11 pp) and W4, and nowhere near
  AWQ-W3's looping collapse (59%). At ≈ 4.2 bpw it carries more bits than W3g128, so the milder effect is
  expected. Untruncated paired accuracy drops 3.4 pp, so Q3_K_M loses some accuracy even on problems it
  finishes, not only through truncation.
- **Q8_0** is lossless within noise on every metric.
- The pattern holds across the framework change: quantization damage shows up first as more runaway/looping
  generations hitting the cap, and only at 3-bit-class precision does accuracy on finished problems fall.
- Not done: imatrix GGUFs (would be the fairer match for AWQ/GPTQ's calibrated quantization), and more seeds
  to pin down Q4_K_M truncation.

### Generation-cap simulation on the GGUF runs

`python scripts/budget.py --config configs/gguf.yaml --out results/gguf_budget` (same method as the
vLLM simulation below; one seed). At 32k it reproduces the official accuracies exactly.

| config | 8k acc / Mtok | 16k acc / Mtok | 32k acc / Mtok | truncated token share at 32k |
|---|---|---|---|---|
| llama.cpp BF16 | 76.8 / 1.96 | 83.4 / 2.52 | 85.0 / 3.02 | 15% |
| Q8_0 | 75.8 / 1.97 | 82.6 / 2.52 | 84.2 / 3.00 | 22% |
| Q4_K_M | 74.8 / 2.08 | 82.0 / 2.76 | 84.0 / 3.36 | 22% |
| Q3_K_M | 72.4 / 2.15 | 78.6 / 2.88 | 80.2 / 3.72 | 39% |
| *vLLM BF16 (3 seeds)* | *77.7 / 1.94* | *83.6 / 2.45* | *85.0 / 2.90* | *20%* |
| *vLLM GPTQ-W3 (3 seeds)* | *68.4 / 2.12* | *72.7 / 2.97* | *74.4 / 4.21* | *49%* |

![GGUF accuracy vs total tokens](results/gguf_budget.svg)

- llama.cpp BF16's cap curve sits on top of vLLM BF16's, which is a third check that the two frameworks agree.
- The vLLM conclusion carries over: going from 32k to 16k costs every GGUF config about 1.6–2.0 pp and saves
  16–23% of the tokens. The saving is largest for Q3_K_M, where 39% of all tokens at 32k go to the 9%
  of samples that never finish. On an edge device, a 16k cap is close to a free win for Q3_K_M.
- Q3_K_M at 16k (78.6%, 2.88 M tokens) beats vLLM GPTQ-W3 at 32k (74.4%, 4.21 M) on both axes.

## 2026-10-31 — Full reproduction: MATH-500 (500) × 3 seeds, GSM8K (first 100) × 3 seeds

Setup identical to the pilot except: MATH-500 all 500 problems, seeds 42/43/44 (pilot outputs
reused for seed 42, first 100). Everything is computed per seed, then mean ± sample std over
seeds. Summary: `results/full.csv`, `results/full.md`, per seed `results/full_per_seed.csv`
(`scripts/analyze.py --config configs/full.yaml`).

### MATH-500 vs paper Table 1 (DeepSeek-R1-Distill-Qwen-1.5B)

Paper values re-checked against the LaTeX source of arXiv:2504.04823v2 (`tables/main_table.tex`).
Δ/σ = Δ / √(σ_ours² + σ_paper²), both σ from 3 seeds; **bold** = |Δ/σ| > 2.

| quantization | W-A-KV | method | paper | ours | Δ pp | Δ/σ |
|---|---|---|---|---|---|---|
| BF16 | – | – | 84.7 ± 1.5 | 85.0 ± 1.3 | +0.3 | +0.2 |
| weight-only | 4-16-16 | AWQ | 81.4 ± 1.6 | 82.5 ± 0.5 | +1.1 | +0.7 |
| weight-only | 4-16-16 | GPTQ | 83.0 ± 1.0 | 83.4 ± 1.4 | +0.4 | +0.2 |
| weight-only | 3-16-16 | AWQ | 48.1 ± 0.3 | 44.6 ± 0.7 | −3.5 | **−4.6** |
| weight-only | 3-16-16 | GPTQ | 75.3 ± 0.4 | 74.4 ± 0.7 | −0.9 | −1.1 |
| KV cache | 16-16-4 | KVQuant* | 83.9 ± 0.3 | – | | |
| KV cache | 16-16-4 | QuaRot | 1.5 ± 0.1 | – | | |
| KV cache | 16-16-3 | KVQuant* | 65.7 ± 1.2 | – | | |
| KV cache | 16-16-3 | QuaRot | 1.3 ± 0.4 | – | | |
| weight-act. | 8-8-8 | SmoothQuant | 78.9 ± 1.0 | – | | |
| weight-act. | 8-8-8 | QuaRot | 84.2 ± 0.9 | – | | |
| weight-act. | 8-8-8 | FlatQuant | 85.0 ± 0.5 | – | | |
| weight-act. | 4-4-4 | MXFP4 | 1.1 ± 0.5 | – | | |
| weight-act. | 4-4-4 | QuaRot | 1.4 ± 1.1 | – | | |
| weight-act. | 4-4-4 | FlatQuant | 66.1 ± 1.7 | – | | |

- **This corrects the pilot's accuracy offset.** On the full set all four BF16/W4/GPTQ-W3
  configs are within 1.1 pp (≤ 1.1σ) of the paper. The pilot's +3 to +6 pp came from the
  easier first-100 subset plus single-seed noise, not from the setup.
- **AWQ-W3 is the only flag: −3.5 pp, 4.6σ.** Both σ are small (0.7 / 0.3 from 3 seeds each,
  so σ itself is uncertain), and AWQ-W3 is where truncation grading matters most: 57% of its
  outputs hit 32k and are graded on their last number, so small differences in how the loops
  end move the score. Most likely a calibration-set / kernel difference that only shows up in
  this regime; not chased further.
- GSM8K (first 100 only, not comparable to the paper's 1319): nothing over 2σ
  (BF16 +3.8 pp = 1.9σ, AWQ-W3 −5.5 pp = 1.9σ).
- Untested rows (KV cache, weight-activation) need fast-hadamard-transform / real kernels;
  see Environment changes.

### Where the extra tokens go (MATH-500, 3 seeds)

Excess tokens = Σ tokens(quantized) − Σ tokens(BF16) over the same problems and seed.
"From the tail" = share of the excess on problems where either side hit 32k.
Length ratio and accuracies on problems where **both** BF16 and the quantized model finished.

| config | excess tokens vs BF16 | from the tail | ratio, both correct (median) | acc, both finished: quant / BF16 | Δ pp |
|---|---|---|---|---|---|
| AWQ W4 | +19 ± 1% | 43 ± 15% | 1.14 ± 0.03 | 87.4 / 89.6 | −2.2 ± 1.3 |
| GPTQ W4 | +9 ± 3% | ~100%¹ | 1.00 ± 0.02 | 88.8 / 89.5 | −0.7 ± 0.5 |
| AWQ W3 | +298 ± 30% | 85 ± 3% | 1.72 ± 0.35 | 75.0 / 92.9 | −17.9 ± 3.2 |
| GPTQ W3 | +45 ± 8% | 85 ± 4% | 0.96 ± 0.02 | 83.8 / 90.0 | −6.2 ± 0.6 |

¹ 100 ± 57%: the excess is small, so the non-tail part fluctuates around zero.

- **GPTQ-W4: the extra length is entirely tail.** On problems both models answer correctly it
  is exactly as long as BF16 (1.00); its +9% total comes from more problems that run to 32k
  (6.1% vs 3.6%). GPTQ-W3 is the same: correct answers are BF16-length (0.96), and 85% of
  its +45% comes from the tail.
- **AWQ-W4 is not just tail.** It is ~14% longer on problems both get right, consistently
  across seeds (1.12–1.18, also on GSM8K), and less than half of its extra tokens come from
  truncated problems. The median moves as much as the mean (+18% / +19%). This matches the
  pilot (which already said AWQ-W4 is longer even when correct, GPTQ-W4 not), so the full
  run confirms the pilot here. The pilot's "W4 is longer mostly because of the tail" holds
  for GPTQ, not AWQ.
- **Untruncated accuracy is close to BF16 for W4.** On the same set of finished problems,
  W4 loses 0.7 (GPTQ) / 2.2 (AWQ) pp, inside or near seed noise. So most of W4's official
  drop (−1.6 / −2.5 pp) is about **finishing**, not about being wrong once it finishes. That
  is not true at W3: GPTQ-W3 is −6 pp and AWQ-W3 −18 pp even on finished problems, so W3
  also reasons worse, on top of looping more.
- Earlier "untruncated acc" numbers (`full.md`) are each over that config's own finished set.
  The paired comparison above uses the intersection and is the fair one.

### Offline generation-cap simulation (no new runs)

`scripts/budget.py` → `results/budget.{csv,md,svg}`. Cap C ∈ {4k, 8k, 16k, 32k}: a sample is
correct only if it was correct and its final answer (last `\boxed{}`, else the last occurrence
of the extracted answer) ends within the first C tokens. Tokens = Σ min(output, C). Checks:
32k reproduces the official accuracy for every config, and re-grading the trace cut right after
the located answer kept 300/300 random correct samples correct. Note that the rule is
conservative: an answer boxed early and repeated later counts only at its last position.

MATH-500, mean over 3 seeds (total tokens per seed in M; trunc. share = tokens spent on samples
that ran past the cap / all tokens):

| config | 4k acc / M tok / trunc. share | 8k | 16k | 32k |
|---|---|---|---|---|
| BF16 | 62.4 / 1.42 / 52% | 77.7 / 1.94 / 39% | 83.6 / 2.45 / 28% | 85.0 / 2.90 / 20% |
| AWQ W4 | 57.2 / 1.52 / 56% | 73.3 / 2.15 / 45% | 80.9 / 2.84 / 34% | 82.5 / 3.46 / 25% |
| GPTQ W4 | 61.7 / 1.43 / 52% | 76.2 / 1.98 / 42% | 81.8 / 2.55 / 32% | 83.4 / 3.17 / 32% |
| AWQ W3 | 18.6 / 1.88 / 89% | 27.9 / 3.46 / 87% | 36.9 / 6.35 / 88% | 44.6 / 11.53 / 81% |
| GPTQ W3 | 55.6 / 1.45 / 59% | 68.4 / 2.12 / 51% | 72.7 / 2.97 / 48% | 74.4 / 4.21 / 49% |

![accuracy vs total tokens](results/budget.svg)

- **16k costs ~1.5 pp and saves 15–30% tokens** for BF16, W4 and GPTQ-W3 (BF16: −1.4 pp,
  −15%; GPTQ-W3: −1.7 pp, −29%). AWQ-W3 loses 7.7 pp at 16k; it needs the length.
- **A small tail eats a large share of compute.** At 32k, BF16's 3.6% truncated samples take
  20% of all tokens; GPTQ-W4 32%, GPTQ-W3 49%, AWQ-W3 81%.
- **The ranking is the same at every cap**, but AWQ-W4's gap to BF16 widens at small caps
  (−2.5 pp at 32k → −5.2 at 4k), because its correct answers are longer. GPTQ-W4 tracks BF16
  at every cap (−0.7 at 4k).
- GSM8K (100 problems) shows the same pattern with smaller tails; see `results/budget.md`.

## 2026-10-30 — Pilot: DeepSeek-R1-Distill-Qwen-1.5B, W4/W3 AWQ/GPTQ

Setup: GSM8K and MATH-500, **first 100 problems each, seed 42, one sample per problem**;
T=0.6, top-p 0.95, 32768-token context. Paper (Liu et al. 2025, arXiv:2504.04823v2,
Table 1) uses full test sets (GSM8K 1319, MATH-500 500) and averages 3 seeds.
Raw numbers: `results/pilot.csv`; full tables: `results/analysis.md`
(`scripts/analyze.py`).

### Accuracy vs paper

| config | GSM8K ours | GSM8K paper | Δ | MATH-500 ours | MATH-500 paper | Δ |
|---|---|---|---|---|---|---|
| BF16 | 87.0 | 84.5 ± 1.3 | +2.5 | 90.0 | 84.7 ± 1.5 | **+5.3** |
| AWQ W4 g128 | 83.0 | 82.7 ± 0.7 | +0.3 | 86.0 | 81.4 ± 1.6 | +4.6 |
| GPTQ W4 g128 | 86.0 | 83.3 ± 0.6 | +2.7 | 89.0 | 83.0 ± 1.0 | **+6.0** |
| AWQ W3 g128 | 56.0 | 64.5 ± 1.3 | **−8.5** | 49.0 | 48.1 ± 0.3 | +0.9 |
| GPTQ W3 g128 | 78.0 | 77.8 ± 0.7 | +0.2 | 78.0 | 75.3 ± 0.4 | +2.7 |

Bold: |Δ| > 5 pp. Binomial SE at n=100 is 3–5 pp, so each flag is ~1–1.7 SE.

- **BF16 is consistent on GSM8K, high on MATH-500 (+5.3).** The first 100 MATH-500
  problems are easier than the full set (levels 1–2: 36% vs 27%). Reweighting BF16's
  per-level accuracy to the full level mix gives ~89.1, so difficulty explains only ~1 pp;
  the rest is within single-seed n=100 noise. All MATH-500 configs except AWQ-W3 sit
  +3 to +6 pp above the paper, consistent with a shared subset/seed offset rather than a
  per-method problem.
- **AWQ-W3 GSM8K −8.5** is the only flag in the "worse than paper" direction. 45% of its
  GSM8K answers are truncated, and those are graded by whatever number appears last
  (see below), which makes the score noisy. Needs more problems/seeds before reading
  anything into it.
- The paper's qualitative picture reproduces: W4 is near-lossless for both methods,
  GPTQ-W3 costs ~9–12 pp, AWQ-W3 collapses (−31 GSM8K, −41 MATH-500 vs our BF16).

### Truncation and how it is graded

Grading matches upstream: same math-verify extraction configs, `fallback_mode="first_match"`,
precision 5. Upstream (lighteval `extractive_match`) has no special case for truncated
outputs: the text is graded like any other — highest-priority match type first
(`\boxed{}`), rightmost match within it, else the rightmost number/expression. So a trace
that ends in a repetition loop (e.g. `... = 18 ... the the the the`) is graded on its last
number and can count as correct. Our results do the same, so the official accuracy
above is upstream-compatible. One minor difference: if the *gold* fails to extract,
upstream compares the raw string while we score 0 — it never happened here (0/1000).

| config | dataset | truncation rate | official acc | untruncated acc | strict acc¹ | truncated but correct |
|---|---|---|---|---|---|---|
| BF16 | GSM8K | 1% | 87.0 | 86.9 (n=99) | 86.0 | 1 |
| AWQ W4 | GSM8K | 6% | 83.0 | 86.2 (n=94) | 81.0 | 2 |
| GPTQ W4 | GSM8K | 4% | 86.0 | 89.6 (n=96) | 86.0 | 0 |
| AWQ W3 | GSM8K | 45% | 56.0 | 80.0 (n=55) | 44.0 | 12 |
| GPTQ W3 | GSM8K | 9% | 78.0 | 83.5 (n=91) | 76.0 | 2 |
| BF16 | MATH-500 | 3% | 90.0 | 92.8 (n=97) | 90.0 | 0 |
| AWQ W4 | MATH-500 | 6% | 86.0 | 91.5 (n=94) | 86.0 | 0 |
| GPTQ W4 | MATH-500 | 5% | 89.0 | 90.5 (n=95) | 86.0 | 3 |
| AWQ W3 | MATH-500 | 55% | 49.0 | 77.8 (n=45) | 35.0 | 14 |
| GPTQ W3 | MATH-500 | 12% | 78.0 | 87.5 (n=88) | 77.0 | 1 |

¹ truncated counted wrong, over all 100.

- Much of the damage shows up as **non-termination**: truncation goes 1–3% (BF16) →
  4–6% (W4) → 9–12% (GPTQ-W3) → 45–55% (AWQ-W3). On problems that do finish, W4 and
  GPTQ-W3 are within ~5 pp of BF16 (86.9 / 92.8); AWQ-W3 is still clearly worse on
  finished MATH-500 problems (77.8, −15) and less so on GSM8K (80.0, −7).
- Untruncated accuracy is computed on a different (easier) subset per config, so it is
  not a fair ranking on its own; read it together with the truncation rate.
- 26 of AWQ-W3's 100 truncated outputs were graded correct (24 had no `\boxed{}` at all).
  Under strict grading AWQ-W3 drops to 44 / 35.

### Output length

Paired ratio = tokens(quantized) / tokens(BF16) on the same problem, median / geometric
mean, split by whether the quantized answer is correct. Both sides cap at ~32k tokens.

| config | dataset | mean | median | ratio, correct | ratio, wrong |
|---|---|---|---|---|---|
| BF16 | GSM8K | 2645 | 1554 | – | – |
| AWQ W4 | GSM8K | 4354 | 1829 | 1.12 / 1.09 (n=83) | 1.73 / 2.04 (n=17) |
| GPTQ W4 | GSM8K | 3660 | 1557 | 1.07 / 0.98 (n=86) | 1.74 / 2.00 (n=14) |
| AWQ W3 | GSM8K | 18480 | 21724 | 1.97 / 3.11 (n=56) | 14.24 / 10.02 (n=44) |
| GPTQ W3 | GSM8K | 5130 | 1482 | 0.90 / 0.96 (n=78) | 2.81 / 2.30 (n=22) |
| BF16 | MATH-500 | 4943 | 2628 | – | – |
| AWQ W4 | MATH-500 | 6133 | 3237 | 1.12 / 1.18 (n=86) | 1.68 / 1.45 (n=14) |
| GPTQ W4 | MATH-500 | 5556 | 2640 | 1.00 / 1.05 (n=89) | 1.18 / 1.16 (n=11) |
| AWQ W3 | MATH-500 | 22203 | 32638 | 2.70 / 3.23 (n=49) | 10.63 / 6.97 (n=51) |
| GPTQ W3 | MATH-500 | 7555 | 2966 | 1.02 / 0.97 (n=78) | 2.39 / 2.80 (n=22) |

- Means are dominated by the truncated tail; medians tell a different story. GPTQ-W4 and
  GPTQ-W3 have BF16-like medians (1557 / 1482 vs 1554 on GSM8K), while their means are
  +38% / +94%.
- When the quantized model is **right**, it uses about as many tokens as BF16 (ratio
  ~0.9–1.2) for everything except AWQ-W3 (~2–3×). When it is **wrong**, it runs
  1.2–2.8× longer (W4, GPTQ-W3) and 7–14× for AWQ-W3, i.e. errors come with
  over-long/looping reasoning rather than short wrong answers.
- AWQ-W4 is ~10–20% longer than BF16 even on correct answers; GPTQ-W4 is not.

### Next

- More problems and the paper's 3 seeds before treating any ±5 pp gap as real. For
  scale: this eval (5 configs × 2 datasets × 100 problems) took 1 h 44 min; calibration
  50 min; all 4 quantizations ~23 min.
- Report strict accuracy and truncation rate alongside the upstream-compatible number.

## Environment changes vs upstream

Details and reasons are in README → "Differences from upstream and why". Summary:

- **Stack** for RTX 5080 (sm_120), WSL2, driver 616.56: torch 2.13.0+cu130, vLLM 0.32.0
  (PyPI; upstream: ~0.7 source build + custom model classes, not needed for weight-only
  fake quant), transformers 5.19.0 (upstream 4.47.1).
- **Evaluator**: `scripts/generate.py` + math-verify 0.9.0 instead of the lighteval fork
  (pinned to the old vLLM API); same prompt, sampling, extraction configs and precision.
- **Upstream code unmodified**, run through `scripts/_upstream.py` shims for transformers 5:
  `Qwen2DecoderLayer` tuple return + RoPE from `position_ids` (AWQ/GPTQ layer loops), and
  `from_pretrained(use_auth_token=…)` → `token` (removed alias; made both GPTQ runs fail
  at model load on 2026-10-29). Neither touches the quantization algorithms.
- Not installed: fast-hadamard-transform / xformers (need nvcc; rotation methods only,
  stubbed to fail loudly), AutoAWQ / GPTQModel / llm-compressor (real INT4 packing only).
- **Calibration** kept at upstream's 32768-token context: upstream GPTQ samples 2048-token
  windows from the concatenation of all 256 traces, so shorter traces would change the
  calibration set.
- **Operational**: generation, quantization and the pipeline are resumable
  (`.partial` append-per-problem, `.tmp` + rename for checkpoints); `scripts/status.py`
  and per-step error summaries in `logs/pipeline.log`.
