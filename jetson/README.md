# Jetson deployment: accuracy, latency and energy of quantized R1 distills

Runs the workstation's llama.cpp MATH-500 evaluation on a Jetson Orin (reComputer) with the same commit,
server settings, prompts (token ids) and sampling, and adds per-problem energy from `tegrastats`.
Output records have the workstation format, so `scripts/analyze.py` and the other reports read them.

| file | what |
|---|---|
| `build_llama.sh` | builds llama.cpp 0ec4027 with CUDA for Orin (sm_87): llama-server, llama-cli, llama-bench |
| `models.md`, `models.sha256` | GGUF list: sizes, memory per model, how to copy and check them |
| `data/math500.jsonl`, `data/meta.json` | MATH-500 prompts as token ids + gold solutions, forced-answer ids (`make_prompts.py`, run on the workstation) |
| `measure_idle.py` | idle power (model loaded, no request) → `idle/<model>.json` |
| `eval_power.py` | the evaluation: per-problem tokens, latency, energy (gross and minus idle); `--budget B` = budget forcing |
| `grade.py` | grades (math_verify, as on the workstation) and writes the summary table |
| `run_jetson.sh` | default queue: idle, 32k and forcing at 8k / 16k per model, then grading |
| `power.py`, `common.py` | tegrastats sampler and energy integral; llama-server and device info |
| `fake_tegrastats.py` | tegrastats stand-in for dry runs off the Jetson |

Only the Python 3 standard library is needed to generate and measure; grading needs `math-verify`.

## 1. Setup (once)

```bash
sudo apt install -y git cmake build-essential python3-pip   # JetPack 6 already has CUDA in /usr/local/cuda
git clone https://github.com/coolBill223/quantized-reasoning-edge && cd quantized-reasoning-edge/jetson
./build_llama.sh                         # ~/llama.cpp, 20-40 min; JOBS=2 ./build_llama.sh if it runs out of memory
pip3 install math-verify==0.9.0          # optional, for grading on the device
mkdir -p models                          # copy the GGUFs (models.md), then:
(cd models && sha256sum -c ../models.sha256 --ignore-missing)
tegrastats --interval 1000               # should list VDD_IN (Orin NX / Nano) or VDD_GPU_SOC ... (AGX); Ctrl-C
```

**Power mode.** Fix it before measuring and keep it the same for idle and runs; both are recorded in every
output (`nvpmodel -q`). E.g. `sudo nvpmodel -m 0` (MAXN on most modules, see `nvpmodel -p --verbose`). Whether to
run `sudo jetson_clocks` is a choice: it pins the clocks to max (stable timings, higher idle power), and then idle
must be measured with it too. Keep the fan setting fixed and no other load (close the desktop browser).

## 2. Quick check (~5 min)

```bash
~/llama.cpp/build/bin/llama-bench -m models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf -p 512 -n 128   # decode tok/s
python3 measure_idle.py --gguf models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf --settle 10 --seconds 30 --out idle/test.json
python3 eval_power.py --gguf models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf --config_name test-force1k \
  --max_samples 3 --budget 1024 --idle idle/test.json --out_dir results_test
python3 grade.py results_test/test-force1k/MATH-500.jsonl
```

The decode speed from llama-bench (tg128) gives the run time: tokens ≈ problems × mean tokens below.

## 3. Full runs

```bash
tmux new -s jetson ./run_jetson.sh                              # default: 1.5B Q4_K_M and Q8_0, first 100, 32k + forcing 8k/16k
N=50 MODELS="DeepSeek-R1-Distill-Qwen-7B-Q4_K_M" BUDGETS="8192" tmux new -s jetson7b ./run_jetson.sh
```

Done when `results/<config>/MATH-500.jsonl` exists for every run (it is written only when the run is complete)
and `logs/run_jetson.log` ends with `run_jetson finished; failed: ...`. Reruns skip finished runs and resume
interrupted ones. Then `results/summary.md` (if math-verify is installed), or copy `results/` back and run
`python jetson/grade.py jetson/results/*/MATH-500.jsonl --out jetson/results/summary.md` on the workstation.

Tokens per problem on the 5080 (MATH-500, mean over seeds 42–44) to size the runs:

| model | 32k | forcing 16k | forcing 8k |
|---|---|---|---|
| 1.5B BF16 | 5.6k | 4.8k | 3.8k |
| 1.5B Q4_K_M | 6.5k | 5.4k | 4.1k |
| 1.5B Q3_K_M | 7.3k | 5.7k | 4.3k |

E.g. 100 problems of 1.5B Q4_K_M at 32k = 650k tokens; at 40 tok/s that is about 4.5 h, forcing 8k about 3 h.

## 4. What is measured

- **Per problem**: `t_start` / `t_end` (wall clock around the request(s)), `latency_s`, `output_tokens`, llama.cpp
  `timings` (prefill and decode speed), `energy_J` and `energy_net_J` per rail and `total`.
- **Energy**: tegrastats every 100 ms on a pseudo-terminal (line-buffered), each line stamped on arrival; power
  is held from one sample to the next and integrated over [t_start, t_end]. *total* = VDD_IN (module input) when
  the module has it, else the sum of the rails (AGX Orin). *net* = minus the idle power of the same model and
  power mode, i.e. the energy the problem adds on top of keeping the model loaded. With `--parallel > 1` each
  power slice is split evenly among the problems running then (default 1: no overlap, exact attribution).
- **Budget forcing** (`--budget B`): at most B tokens; if B is hit, `\n</think>\n\nThe final answer is \boxed{`
  is appended (without `</think>` if already emitted) and the continuation is streamed and cut as soon as that
  `\boxed{` closes (≤ 64 tokens), so time and energy are those of a real deployment. Same as the workstation's
  offline forcing (`scripts/generate_gguf.py --budget`), which is generated in one go instead.
- **Raw logs** per run: `tegrastats.log` (arrival time + raw line), `server.log`, `jobs.jsonl` (settings,
  `nvpmodel -q`, L4T version, wall time of each (resumed) job).

## 5. Notes

- tegrastats on JetPack 6 shows the rails without root. If `measure_idle.py` says "no power rails", check
  `tegrastats` by hand, or run the scripts with `sudo -E`.
- The 32k cap is for comparability with the workstation; on 8 GB modules use `CTX=16384` for 7B (models.md).
- Results with different `nvpmodel` modes, `jetson_clocks` or `--parallel` are not comparable; keep one
  configuration per table.
- Dry run anywhere: `--tegrastats "python3 fake_tegrastats.py"` (synthetic power that follows nvidia-smi load).
