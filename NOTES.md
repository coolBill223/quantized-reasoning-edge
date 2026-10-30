# Notes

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
