# quantized-reasoning-edge

Weight-only quantization of small reasoning LLMs on a single consumer GPU
(RTX 5080, 16 GB). First target: **DeepSeek-R1-Distill-Qwen-1.5B**.

| Config | Method |
|---|---|
| BF16 | baseline |
| W4A16 g128 | AWQ, GPTQ |
| W3A16 g128 | AWQ, GPTQ |

Benchmarks (pilot): GSM8K and MATH-500, first 100 problems each.
Metrics: accuracy and mean output tokens → `results/*.csv`.

## Layout

```
configs/      experiment configs
scripts/      quantize / eval / summarize entry points
logs/         run logs (git-ignored)
results/      CSV summaries (raw generations git-ignored)
third_party/  reference code, git-ignored
              (ruikangliu/Quantized-Reasoning-Models)
```

## Reference

Liu et al., *Quantization Hurts Reasoning? An Empirical Study on Quantized
Reasoning Models*, COLM 2025. arXiv:2504.04823.

## Environment

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/smoke_test.py      # GPU arch, vLLM BF16, math-verify, upstream imports
scripts/download.sh                         # model + GSM8K, MATH-500, pile-val, NuminaMath-1.5 (~4.4 GB)
```

## Running

```bash
tmux new -s pipeline scripts/run_pipeline.sh
.venv/bin/python scripts/status.py    # done / partial / todo per output, any time
```

Calibration traces → AWQ/GPTQ W4/W3 → eval → `results/pilot.csv`.
`logs/pipeline.log` gets a status table at start and end, and on a failed step
the exception lines from that step's logs. Every step is resumable; after a
crash, rerun the same command:

- `generate.py` (calibration and eval) appends each finished problem to
  `<out>.partial` as soon as vLLM completes it, and on restart generates only the
  missing indices. The final file (upstream JSON-list format for calibration,
  JSONL for eval) is written in dataset order once all problems are done, so its
  existence means "complete". Per-request seeds are unchanged; a resumed request
  is batched with different neighbours, so it is not bit-identical to an
  uninterrupted run (vLLM batch numerics), same as rerunning upstream.
- `quantize.py` saves into `<out>.tmp` and renames on success.

**Calibration length stays at 32768.** Upstream GPTQ (`data_utils.get_reasoning_data`)
does not truncate per sample: it concatenates all 256 prompt+trace texts into
one token stream and draws 128 random 2048-token windows from anywhere in it.
Capping `max_new_tokens` would cut the late part of long traces out of that
stream (and shift every window), so it would change the calibration set.

`requirements.txt` is a `pip freeze` of the working environment
(Python 3.12.3, WSL2, driver 616.56).

### Differences from upstream and why

| Component | Upstream pin | Here | Reason |
|---|---|---|---|
| torch | 2.5.1 (cu12.4) | 2.13.0+cu130 | 2.5.1 has no sm_120 (Blackwell) kernels; RTX 5080 needs CUDA ≥ 12.8 |
| vLLM | source build of a Jan-2025 commit (~0.7) + custom fake-quant model classes | 0.32.0 PyPI wheel | old vLLM has no sm_120 support and needs a source build (no `nvcc` here). Weight-only AWQ/GPTQ fake-quant checkpoints are plain `Qwen2ForCausalLM` BF16 weights, so stock vLLM loads them; the custom classes are only needed for KV/activation/rotation methods |
| transformers | 4.47.1 | 5.19.0 | pulled in by vLLM 0.32; upstream `methods/` code is unmodified, with the two API shims below applied by `scripts/_upstream.py` and verified per step |
| ↳ `from_pretrained(use_auth_token=...)` | accepted (deprecated alias of `token`) | shim renames it to `token` | transformers 5 removed the alias, so upstream `model_utils.get_model()` failed with `TypeError: ... unexpected keyword argument 'use_auth_token'` before GPTQ started. API incompatibility only: the argument is `None` here (local weights), so the loaded model and the GPTQ algorithm are unchanged |
| ↳ `Qwen2DecoderLayer` call contract | returns a tuple; computes RoPE from `position_ids` | shim restores both | transformers 5 returns a bare tensor (upstream's `layer(...)[0]` would silently take batch element 0) and requires `position_embeddings`, which upstream's AWQ/GPTQ layer loops don't pass. Restores the 4.47 behaviour; the quantization math is untouched |
| accelerate / datasets | 0.27.2 / 3.3.1 | 1.15.0 / 5.1.0 | compatibility with the above |
| lighteval (custom fork) | evaluation harness | not used; `scripts/` evaluator + `math-verify` 0.9.0 | lighteval fork is pinned to the old vLLM API. math-verify is the same answer extraction/verification backend lighteval's math metrics use |
| fast-hadamard-transform, xformers | source builds | not installed | need `nvcc`; only used by rotation methods (QuaRot/FlatQuant). `scripts/_upstream.py` registers a stub that raises if called |
| AutoAWQ / GPTQModel / llm-compressor | optional | not installed | only needed for real (packed INT4) quantization, which upstream supports for W4 only |
