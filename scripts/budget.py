"""Offline generation-budget simulation from existing multi-seed outputs (no new generation).

For each cap C in --caps, a sample counts correct only if it was correct and its final answer
ends within the first C output tokens. Final answer = last `\\boxed{...}` (closing brace), else
the last occurrence of the extracted answer string, else the end of the output. Tokens are
counted as min(output_tokens, C); a sample is truncated at C if it ran past C or hit the
original 32768-token limit. At the original limit this reproduces the official accuracy.

Writes results/budget.csv (per config × dataset × cap: mean ± std over seeds), results/budget.md
and results/budget.svg (accuracy vs total tokens, one line per config, one panel per dataset).
"""
import argparse
import bisect
import csv
import json
import math
import os
import statistics

from transformers import AutoTokenizer

import plan
from analyze import ORDER, mean_std, table

# categorical slots 1-5 of the dataviz reference palette (light), fixed order = config order
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]


def dash(c):
    return "6 4" if "w3" in c or "q3" in c else ""


def boxed_end(text):
    """Char index just past the last complete \\boxed{...}, or None."""
    start = text.rfind("\\boxed")
    while start != -1:
        i = text.find("{", start)
        if i != -1:
            depth = 0
            for j in range(i, len(text)):
                depth += {"{": 1, "}": -1}.get(text[j], 0)
                if depth == 0:
                    return j + 1
        start = text.rfind("\\boxed", 0, start)
    return None


def answer_token(tok, rec):
    """Number of output tokens up to and including the end of the final answer."""
    text = rec["output"]
    end = boxed_end(text)
    if end is None and rec["extracted_answer"]:
        i = text.rfind(rec["extracted_answer"])
        end = i + len(rec["extracted_answer"]) if i != -1 else None
    if end is None:
        return rec["output_tokens"]
    offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    starts = [s for s, _ in offsets]
    # tokens whose span starts before `end`; rescale in case re-tokenization differs from generation
    n = bisect.bisect_left(starts, end)
    return min(rec["output_tokens"], math.ceil(n * rec["output_tokens"] / max(len(offsets), 1)))


def simulate(recs, cap):
    n = len(recs)
    correct = sum(r["correct"] and r["answer_tok"] <= cap for r in recs)
    used = [min(r["output_tokens"], cap) for r in recs]
    cut = [u for r, u in zip(recs, used) if r["output_tokens"] > cap or r["finish_reason"] == "length"]
    return {"acc": 100 * correct / n, "total_tok": sum(used), "trunc": 100 * len(cut) / n,
            "trunc_tok_share": 100 * sum(cut) / sum(used)}


KEYS = [("acc", ".1f"), ("total_tok", ".0f"), ("trunc", ".1f"), ("trunc_tok_share", ".1f")]


def svg(agg, datasets, caps, path, order, n_seeds):
    W, H, ml, mr, mt, mb, gap = 460, 380, 56, 16, 80, 48, 24
    legend_w = ml + sum(36 + 7.2 * len(c) for c in order)   # one legend row may be wider than one panel
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{max(W * len(datasets) + gap, legend_w):.0f}" height="{H}" '
           'font-family="system-ui, sans-serif" font-size="12">',
           f'<rect width="100%" height="100%" fill="#fcfcfb"/>']
    lx = ml
    for c, col in zip(order, COLORS):
        out.append(f'<line x1="{lx}" x2="{lx + 22}" y1="56" y2="56" stroke="{col}" stroke-width="2" '
                   f'stroke-dasharray="{dash(c)}"/><circle cx="{lx + 11}" cy="56" r="4" fill="{col}"/>'
                   f'<text x="{lx + 28}" y="60" fill="#0b0b0b">{c}</text>')
        lx += 36 + 7.2 * len(c)
    for p, ds in enumerate(datasets):
        x0 = p * (W + gap)
        pts = {c: [agg[c, ds, cap] for cap in caps] for c in order if (c, ds, caps[0]) in agg}
        # log2 x axis: caps double, and AWQ-W3 spends ~4x more tokens than the rest
        toks = [a["total_tok"][0] / 1e6 for v in pts.values() for a in v]
        lo, hi = math.floor(math.log2(min(toks))), math.ceil(math.log2(max(toks)))
        ymin = max(0, math.floor(min(a["acc"][0] for v in pts.values() for a in v) / 10) * 10)
        X = lambda v: x0 + ml + (math.log2(v / 1e6) - lo) / (hi - lo) * (W - ml - mr)
        Y = lambda v: mt + (100 - v) / (100 - ymin) * (H - mt - mb)
        out.append(f'<text x="{x0 + ml}" y="22" fill="#0b0b0b" font-weight="600" font-size="13">'
                   f'{ds}: accuracy vs total tokens</text>'
                   f'<text x="{x0 + ml}" y="38" fill="#52514e">'
                   f'points left→right: cap {" / ".join(f"{c // 1024}k" for c in caps)}'
                   f'{"; bars ± std over seeds" if n_seeds > 1 else "; one seed"}</text>')
        for v in range(ymin, 101, 10):
            out.append(f'<line x1="{x0 + ml}" x2="{x0 + W - mr}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#e8e7e3"/>'
                       f'<text x="{x0 + ml - 6}" y="{Y(v) + 4:.1f}" text-anchor="end" fill="#52514e">{v}</text>')
        for e in range(lo, hi + 1):
            out.append(f'<text x="{X(2 ** e * 1e6):.1f}" y="{H - mb + 16}" text-anchor="middle" fill="#52514e">'
                       f'{2 ** e:g}</text>')
        out.append(f'<line x1="{x0 + ml}" x2="{x0 + W - mr}" y1="{H - mb}" y2="{H - mb}" stroke="#a3a29d"/>')
        out.append(f'<text x="{x0 + ml + (W - ml - mr) / 2}" y="{H - 10}" text-anchor="middle" fill="#52514e">'
                   'total output tokens, millions (log scale, mean over seeds)</text>')
        out.append(f'<text transform="translate({x0 + 14},{mt + (H - mt - mb) / 2}) rotate(-90)" '
                   'text-anchor="middle" fill="#52514e">accuracy % (answer within cap)</text>')
        for c, v in pts.items():
            col = COLORS[order.index(c)]
            xy = [(X(a["total_tok"][0]), Y(a["acc"][0]), a) for a in v]
            out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" stroke-dasharray="{dash(c)}" '
                       f'points="{" ".join(f"{x:.1f},{y:.1f}" for x, y, _ in xy)}"/>')
            for (x, y, a), cap in zip(xy, caps):
                s = 0 if math.isnan(a["acc"][1]) else a["acc"][1]
                out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{Y(a["acc"][0] - s):.1f}" '
                           f'y2="{Y(a["acc"][0] + s):.1f}" stroke="{col}" stroke-width="1.5"/>'
                           f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#fcfcfb" stroke-width="2">'
                           f'<title>{c} @ {cap // 1024}k: {a["acc"][0]:.1f} ± {s:.1f}%, '
                           f'{a["total_tok"][0] / 1e6:.2f}M tokens</title></circle>')
    out.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/full.yaml")
    p.add_argument("--caps", default="4096,8192,16384,32768")
    p.add_argument("--out", default="results/budget")
    args = p.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg, runs = plan.load(args.config)
    caps = [int(c) for c in args.caps.split(",")]
    tok = AutoTokenizer.from_pretrained(cfg["model"])

    per = {}
    for r in runs:
        recs = [json.loads(l) for l in open(r.path)]
        for x in recs:
            x["answer_tok"] = answer_token(tok, x) if x["correct"] else math.inf
        for cap in caps:
            per.setdefault((r.config, r.dataset, cap), []).append(simulate(recs, cap))

    datasets = list(cfg["datasets"])
    order = [c for c in ORDER if c in cfg["configs"]] + [c for c in cfg["configs"] if c not in ORDER]
    n_seeds = len(cfg["seeds"])
    pm = lambda m, f: f"{m[0]:{f}} ± {m[1]:{f}}" if n_seeds > 1 else f"{m[0]:{f}}"
    agg = {k: {m: mean_std([s[m] for s in v]) for m, _ in KEYS} for k, v in per.items()}
    with open(f"{args.out}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "dataset", "cap", "seeds"] + [f"{m}_{x}" for m, _ in KEYS for x in ("mean", "std")])
        for ds in datasets:
            for c in order:
                for cap in caps:
                    a = agg[c, ds, cap]
                    w.writerow([c, ds, cap, len(per[c, ds, cap])] + [round(v, 3) for m, _ in KEYS for v in a[m]])

    md = ["# Generation-budget simulation (offline, from existing outputs)", "",
          "A sample is correct at cap C only if it was correct and its final answer (last `\\boxed{}`, else the "
          "extracted answer's last occurrence) ends within the first C output tokens. Total tokens = "
          "Σ min(output_tokens, C) over all problems of one seed. *truncated* = ran past C (or hit the original "
          "32768 limit); *truncated token share* = tokens spent on truncated samples / total tokens. "
          + ("Mean ± std over seeds. " if n_seeds > 1 else "One seed. ")
          + f"Plot: `{os.path.basename(args.out)}.svg`.", ""]
    for ds in datasets:
        rows = [[c, f"{cap // 1024}k", *(pm(agg[c, ds, cap][m], f) for m, f in KEYS)]
                for c in order for cap in caps]
        md += [f"## {ds} ({cfg['datasets'][ds]} problems)", "",
               table(["config", "cap", "accuracy %", "total tokens", "truncated %", "truncated token share %"], rows), ""]
    with open(f"{args.out}.md", "w") as f:
        f.write("\n".join(md))
    svg(agg, datasets, caps, f"{args.out}.svg", order, n_seeds)
    print("\n".join(md))
    print(f"wrote {args.out}.csv, {args.out}.md, {args.out}.svg")


if __name__ == "__main__":
    main()
