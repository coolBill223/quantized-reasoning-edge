"""Budget-forcing sweep (RTX 5080, vLLM, MATH-500 500, seed 42) with the Jetson energy each run would cost.

Runs: results/budget_sweep/seed42/<base>+force<k>k (configs/budget_sweep.yaml) and the no-forcing 32k runs
results/full/seed42/<base>. Jetson energy per problem: energy_model.Model of the matching llama.cpp quantization on
the Jetson at MAXN_SUPER (BF16 -> BF16, GPTQ-W4 -> Q4_K_M, GPTQ-W3 -> Q3_K_M), applied to each problem's token count
and forcing. J/correct = sum of estimated energy / # correct; 95 % CI by bootstrap over the 500 problems (10 000
resamples; covers problem sampling, not the model error). GGUF forcing on the same problems (results/forcing/seed42,
llama.cpp on the workstation) is listed as a cross-check of the accuracies.
Writes results/budget_sweep.md and analysis/fig/fig_pareto.{pdf,png}.
  .venv-analysis/bin/python analysis/budget_sweep.py
"""
import json
import os

import numpy as np

import style
from common import ROOT
from energy_model import Model

plt = style.plt
BASES = [("bf16", "BF16", "BF16", "gguf-bf16"), ("gptq-w4g128", "GPTQ-W4", "Q4_K_M", "gguf-q4_k_m"),
         ("gptq-w3g128", "GPTQ-W3", "Q3_K_M", "gguf-q3_k_m")]
KS = [2, 4, 6, 8, 16]
NB, SEED = 10_000, 0
# label placement (dx, dy points, va, ha) where the default (right, below) collides
OFFSET = {("GPTQ-W4", 2): (-4, 0, "center", "right"), ("GPTQ-W3", 2): (4, 2, "bottom", "left"),
          ("GPTQ-W4", 32): (0, 5, "bottom", "center"), ("GPTQ-W3", 8): (0, 5, "bottom", "center")}


def load(path):
    recs = {r["idx"]: r for r in map(json.loads, open(path))}
    assert sorted(recs) == list(range(500)), path
    return [recs[i] for i in range(500)]


def energies(model, recs):
    out = []
    for r in recs:
        if r.get("forced"):
            nf = r["output_tokens"] - r["budget"] - r["answer_tokens"]
            out.append(model.estimate(None, True, r["budget"], nf, r["answer_tokens"]))
        else:
            out.append(model.estimate(r["output_tokens"]))
    return np.array(out)      # (500, 3): gross J, net J, s


def main():
    rng = np.random.default_rng(SEED)
    S = rng.integers(0, 500, size=(NB, 500))
    rows, pts = [], {}
    for base, name, jq, gg in BASES:
        m = Model(jq)
        for k in KS + [32]:
            path = (os.path.join(ROOT, "results", "full", "seed42", base, "MATH-500.jsonl") if k == 32 else
                    os.path.join(ROOT, "results", "budget_sweep", "seed42", f"{base}+force{k}k", "MATH-500.jsonl"))
            recs = load(path)
            c = np.array([r["correct"] for r in recs], float)
            e = energies(m, recs)
            cs = c[S].sum(1)
            jc = {key: (e[:, j].sum() / c.sum(), *np.percentile(e[S, j].sum(1) / cs, [2.5, 97.5]))
                  for key, j in (("gross", 0), ("net", 1))}
            acc_ci = np.percentile(100 * c[S].mean(1), [2.5, 97.5])
            gpath = os.path.join(ROOT, "results", "forcing", "seed42", f"{gg}+force{k}k", "MATH-500.jsonl")
            gacc = 100 * np.mean([r["correct"] for r in load(gpath)]) if os.path.exists(gpath) else None
            row = dict(name=name, jq=jq, k=k, acc=100 * c.mean(), acc_ci=acc_ci,
                       trunc=100 * np.mean([r["finish_reason"] == "length" for r in recs]),
                       forced=100 * np.mean([bool(r.get("forced")) for r in recs]),
                       tok=np.mean([r["output_tokens"] for r in recs]), jc=jc, hours=e[:, 2].sum() / 3600,
                       closed=sum(bool(r.get("closed")) for r in recs if r.get("forced")), gacc=gacc)
            rows.append(row)
            pts.setdefault(name, []).append(row)

    out = ["# Budget-forcing sweep: accuracy vs estimated Jetson energy", "",
           "Accuracy: RTX 5080, vLLM 0.32, MATH-500 all 500 problems, seed 42, T = 0.6, top-p 0.95. Budget B = k × 1024 "
           "tokens: the first B tokens of the 32k run (`results/full/seed42/<base>`), then "
           "`\\n</think>\\n\\nThe final answer is \\boxed{` and ≤ 64 more tokens kept up to the closing brace "
           "(`scripts/generate.py --budget B --prefix_from`, `configs/budget_sweep.yaml`; same method as the GGUF forcing "
           "in results/forcing.md). 32k = the run itself, no forcing (control). *forced* = share of problems that hit B.", "",
           "**Energy is an estimate**, not a measurement: what the same token counts would cost on the Jetson Orin NX "
           "(MAXN_SUPER, llama.cpp, one request at a time), from the position-binned energy model "
           "`analysis/energy_model.py` calibrated on the Jetson's 32k runs (BF16 → BF16, GPTQ-W4 → Q4_K_M, GPTQ-W3 → "
           "Q3_K_M). CI = bootstrap over the 500 problems (problem sampling only).", "",
           "| precision (Jetson model) | budget | acc % [95 % CI] | truncated % | forced % | mean tokens | est. net J/correct [95 % CI] | est. gross J/correct [95 % CI] | est. Jetson h / 500 | acc % GGUF forcing (cross-check) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = r["jc"]
        out.append(f"| {r['name']} ({r['jq']}) | {'32k (none)' if r['k'] == 32 else str(r['k']) + 'k'} | "
                   f"{r['acc']:.1f} [{r['acc_ci'][0]:.1f}, {r['acc_ci'][1]:.1f}] | {r['trunc']:.1f} | {r['forced']:.1f} | "
                   f"{r['tok']:.0f} | {g['net'][0]:.0f} [{g['net'][1]:.0f}, {g['net'][2]:.0f}] | "
                   f"{g['gross'][0]:.0f} [{g['gross'][1]:.0f}, {g['gross'][2]:.0f}] | {r['hours']:.1f} | "
                   f"{'–' if r['gacc'] is None else f"{r['gacc']:.1f}"} |")
    out += ["", "## Error sources of the energy estimate", "",
            "- **Model fit**: on the Jetson's own runs the model reproduces total energy within 0.03 % (32k, in-sample) and "
            "+0.2 to +0.3 % (online force8k runs of BF16 and Q4_K_M, out of sample); per problem the median error is "
            "0.1–0.4 % and the maximum 3.1 % (`analysis/energy_model.py`).",
            "- **Engine / quantization mismatch** (largest, not quantified): token counts come from vLLM with GPTQ "
            "checkpoints on the 5080, the per-token cost from llama.cpp GGUF on the Jetson. GPTQ-W4 and Q4_K_M (or GPTQ-W3 "
            "and Q3_K_M) are different quantizations with different output lengths and accuracies, so each row is "
            "'GPTQ's token counts at Q4_K_M's cost per token', not a run of either model on the Jetson.",
            "- **Position model**: the cost per token is a function of position only, pooled over the 100 Jetson problems; "
            "bins beyond 20k tokens rest on the few problems that got that far (7–11 per run).",
            "- **Forced answer**: re-prefill of prompt + B + forced string at the mean short-prompt prefill speed and the "
            "power at position B (as offline_force.py); prompt length taken as the calibration mean.",
            "- **Measurement**: idle subtraction (net), tegrastats 100 ms sampling; Q3_K_M calibration problems 64–99 "
            "ran with a Claude Code session open on the Jetson (no visible effect, jetson/results/NOTES.md).", ""]
    open(os.path.join(ROOT, "results", "budget_sweep.md"), "w").write("\n".join(out))
    print("\n".join(out))

    fig, axes = plt.subplots(1, 2, figsize=(style.PAGE_W, 2.4))
    colors = {"BF16": style.PREC["BF16"], "GPTQ-W4": style.PREC["W4"], "GPTQ-W3": style.PREC["W3"]}
    for ax, key, lab in [(axes[0], "net", "(a) net energy"), (axes[1], "gross", "(b) gross energy")]:
        for name, rr in pts.items():
            x = [r["jc"][key][0] / 1000 for r in rr]
            y = [r["acc"] for r in rr]
            c = colors[name]
            ax.plot(x, y, color=c, lw=1.2, zorder=2, label=f"{name} (Jetson {rr[0]['jq']})")
            ax.scatter(x[:-1], y[:-1], s=16, color=c, edgecolor="white", linewidth=0.6, zorder=3)
            ax.scatter(x[-1:], y[-1:], s=16, facecolor="white", edgecolor=c, linewidth=1.0, zorder=3)
            for r, xi, yi in zip(rr, x, y):
                dx, dy, va, ha = OFFSET.get((name, r["k"]), (3, -3, "top", "left"))
                ax.annotate("32k" if r["k"] == 32 else f"{r['k']}k", (xi, yi), xytext=(dx, dy), textcoords="offset points",
                            fontsize=6, color=style.TEXT2, va=va, ha=ha)
        ax.set_xlabel(f"estimated Jetson {key} energy per correct answer (kJ)")
        ax.set_title(lab, loc="left")
        ax.set_xlim(0, None)
    axes[0].set_ylabel("MATH-500 accuracy (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3)
    style.save(fig, "fig_pareto")


if __name__ == "__main__":
    main()
