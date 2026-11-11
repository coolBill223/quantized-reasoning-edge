"""Offline estimate of budget-forcing (1k) energy from the 32k smoke run, vs. the online force1k run.
Usage: python3 offline_force.py <jetson_dir>
"""
import json, sys, os
J = sys.argv[1]
sys.path.insert(0, J)
from power import parse, energy

B = 1024
R = os.path.join(J, "results_smoke")
full = [json.loads(l) for l in open(f"{R}/smoke-q4km-32k/MATH-500.jsonl")]
onl = {r["idx"]: r for r in map(json.loads, open(f"{R}/smoke-q4km-force1k/MATH-500.jsonl"))}
idle = json.load(open(os.path.join(J, "idle_smoke/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.json")))["idle_mW"]
meta = json.load(open(os.path.join(J, "data/meta.json")))

samples = []
for line in open(f"{R}/smoke-q4km-32k/tegrastats.log"):
    t, _, rest = line.partition(" ")
    p = parse(rest)
    if p:
        samples.append((float(t), p))

# per-token decode time grows with context: mean over n tokens = a + b*n/2  -> fit a, b on the 32k run
xs = [r["timings"]["predicted_n"] / 2 for r in full]; ys = [r["timings"]["predicted_per_token_ms"] for r in full]
mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs); a = my - b * mx
pp = sum(r["timings"]["prompt_per_second"] for r in full) / len(full)
print(f"decode ms/token(pos) = {a:.2f} + {b*1000:.3f}e-3*pos ; prefill ~{pp:.0f} tok/s")

rows = []
for r in full:
    i, t0 = r["idx"], r["t_start"]
    on = onl[i]
    # generation part: up to token B, measured power of the 32k run over that window
    t_gen = r["timings"]["prompt_ms"] / 1000 + B * (a + b * B / 2) / 1000
    e_gen = energy(samples, t0, t0 + t_gen, idle)["total"]
    p_gen = e_gen / t_gen  # net W during decoding
    # forced part: second request re-prefills prompt+B+force ids (cache_prompt off) and decodes k answer tokens
    k = on["answer_tokens"]  # in the offline pipeline k comes from the offline-generated answer
    t_force = (r["prompt_tokens"] + B + len(meta["force_ids"])) / pp + k * (a + b * (B + 10)) / 1000
    e_off = e_gen + p_gen * t_force
    # identity of the first B tokens: online output = text_B + force string + continuation
    out = on["output"]
    key = "force_after_think" if "</think>" in out[: out.rfind(meta["force_after_think"])] and \
        not out[: out.rfind(meta["force"])].endswith("") else None
    cut = out.rfind(meta["force"]) if meta["force"] in out else out.rfind(meta["force_after_think"])
    prefix = out[:cut]
    same = r["output"].startswith(prefix)
    # first char where they differ
    d = next((j for j, (x, y) in enumerate(zip(prefix, r["output"])) if x != y), None)
    rows.append((i, on["energy_net_J"]["total"], e_off, on["latency_s"], t_gen + t_force, same, d, len(prefix)))

print(f"{'idx':>3} {'online J':>9} {'offline J':>9} {'diff':>6} {'lat on':>7} {'lat off':>7} same1k firstdiff/len")
for i, on_j, off_j, lo, lf, same, d, n in rows:
    print(f"{i:>3} {on_j:9.1f} {off_j:9.1f} {100*(off_j/on_j-1):5.1f}% {lo:7.1f} {lf:7.1f} {str(same):>6} {d}/{n}")
on_m = sum(x[1] for x in rows) / len(rows); off_m = sum(x[2] for x in rows) / len(rows)
print(f"mean online net {on_m:.1f} J, offline {off_m:.1f} J, diff {100*(off_m/on_m-1):+.1f}%; "
      f"identical first 1k: {sum(x[5] for x in rows)}/{len(rows)}")
