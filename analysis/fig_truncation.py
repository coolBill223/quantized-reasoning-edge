"""Truncation on the RTX 5080 reproduction (vLLM, MATH-500 all 500, seeds 42/43/44, 32k cap): quantized models lose
accuracy mainly by not stopping. Per method and seed: truncation rate (finish_reason "length"), accuracy on all problems,
accuracy on the problems that finished (selection-biased: those are easier), and the paired accuracy difference to BF16
on the problems that finished in both runs (same seed). Mean ± sample std over the 3 seeds.
Writes fig/fig_truncation.{pdf,png} and analysis/truncation.md. Reads results/full/seed*/ only.
"""
import json
import os

import numpy as np

import style
from common import ROOT

plt = style.plt
SEEDS = [42, 43, 44]
METHODS = [("bf16", "BF16"), ("gptq-w4g128", "GPTQ-W4"), ("awq-w4g128", "AWQ-W4"),
           ("gptq-w3g128", "GPTQ-W3"), ("awq-w3g128", "AWQ-W3")]


def load(cfg, seed):
    p = os.path.join(ROOT, "results", "full", f"seed{seed}", cfg, "MATH-500.jsonl")
    return {r["idx"]: r for r in map(json.loads, open(p))}


def main():
    st = {}
    for cfg, _ in METHODS:
        v = {k: [] for k in ("trunc", "acc", "untrunc", "d_all", "d_both", "n_both", "trunc_wrong")}
        for s in SEEDS:
            q, b = load(cfg, s), load("bf16", s)
            assert sorted(q) == list(range(500))
            tr = {i for i in q if q[i]["finish_reason"] == "length"}
            fin = [i for i in q if i not in tr]
            both = [i for i in fin if b[i]["finish_reason"] != "length"]
            acc = lambda d, ii: 100 * np.mean([d[i]["correct"] for i in ii])
            v["trunc"].append(100 * len(tr) / 500)
            v["acc"].append(acc(q, range(500)))
            v["untrunc"].append(acc(q, fin))
            v["d_all"].append(acc(q, range(500)) - acc(b, range(500)))
            v["d_both"].append(acc(q, both) - acc(b, both))
            v["n_both"].append(len(both))
            v["trunc_wrong"].append(100 * sum(not q[i]["correct"] for i in tr) / 500)
        st[cfg] = {k: (np.mean(x), np.std(x, ddof=1)) for k, x in v.items()}

    names = [n for _, n in METHODS]
    x = np.arange(len(METHODS))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(style.PAGE_W, 2.2))
    m = [st[c]["trunc"][0] for c, _ in METHODS]
    e = [st[c]["trunc"][1] for c, _ in METHODS]
    a1.bar(x, m, 0.6, yerr=e, color=style.BLUE, error_kw=dict(lw=0.7, capsize=2, ecolor=style.TEXT2))
    for xi, mi, ei in zip(x, m, e):   # value labels past the error bar
        a1.annotate(f"{mi:.1f}", (xi, mi + ei), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7)
    a1.set_xticks(x, names)
    a1.set_ylabel("truncated at 32k (% of problems)")
    a1.set_title("(a) truncation rate", loc="left")
    a1.set_ylim(0, 70)
    a1.grid(axis="x", visible=False)

    w = 0.36
    for k, (key, lab, c) in enumerate([("d_all", "all 500 problems", style.BLUE),
                                       ("d_both", "problems finished by both", style.ORANGE)]):
        mm = [st[cf][key][0] for cf, _ in METHODS[1:]]
        ee = [st[cf][key][1] for cf, _ in METHODS[1:]]
        xx = np.arange(len(mm)) + (k - 0.5) * w
        a2.bar(xx, mm, w - 0.04, yerr=ee, color=c, label=lab, error_kw=dict(lw=0.7, capsize=2, ecolor=style.TEXT2))
        for xi, mi, ei in zip(xx, mm, ee):
            a2.annotate(f"{mi:+.1f}", (xi, mi - ei if mi < 0 else mi + ei), xytext=(0, -2 if mi < 0 else 2),
                        textcoords="offset points", ha="center", va="top" if mi < 0 else "bottom", fontsize=6.5)
    a2.axhline(0, color=style.TEXT2, lw=0.6)
    a2.set_xticks(np.arange(len(METHODS) - 1), names[1:])
    a2.set_ylabel("accuracy − BF16 (pp)")
    a2.set_title("(b) accuracy gap to BF16 (paired, same seed)", loc="left")
    a2.set_ylim(-48, 4)
    a2.legend(loc="lower left", bbox_to_anchor=(0, 0.02))
    a2.grid(axis="x", visible=False)
    style.save(fig, "fig_truncation")

    f = lambda c, k, d=1: f"{st[c][k][0]:.{d}f} ± {st[c][k][1]:.{d}f}"
    out = ["# Truncation and accuracy, RTX 5080 reproduction (vLLM, MATH-500 500 problems, seeds 42/43/44, 32k cap)", "",
           "Mean ± sample std over the 3 seeds. *untruncated* = accuracy over the problems that finished (easier "
           "problems, so not comparable across methods); *Δ finished by both* = accuracy − BF16 on the problems that "
           "finished in both the quantized and the BF16 run of the same seed (paired); *truncated & wrong* = share of "
           "all problems that are truncated and graded wrong (the upper bound of what stopping on time could recover).", "",
           "| method | truncated % | acc % (all) | acc % (untruncated) | Δ acc vs BF16, all (pp) | Δ acc vs BF16, finished by both (pp) | n finished by both | truncated & wrong % |",
           "|---|---|---|---|---|---|---|---|"]
    for c, n in METHODS:
        out.append(f"| {n} | {f(c, 'trunc')} | {f(c, 'acc')} | {f(c, 'untrunc')} | {f(c, 'd_all')} | {f(c, 'd_both')} | "
                   f"{f(c, 'n_both', 0)} | {f(c, 'trunc_wrong')} |")
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "truncation.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
