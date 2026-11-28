"""GGUF runs with vs without the nospace logit penalty (λ=2.0) over seeds: mean ± std over the finished seeds.

No penalty: results/gguf/seed<S>/gguf-<q>; penalty: results/penalty/seed<S>/gguf-<q>+pen2.0-nospace.
Section 1 summarizes each run over the seeds where it is finished (the seeds column says which).
Section 2 pairs penalty with no penalty per seed (only seeds where both are finished): per-seed deltas as
mean ± std, McNemar on gained/lost pooled over seeds × problems, truncations fixed/new pooled.
"""
import argparse
import json
import os

from analyze import mean_std, metrics, table
from penalty_report import geo, mcnemar_p, trunc

QUANTS = ["bf16", "q4_k_m", "q3_k_m"]
PEN = "+pen2.0-nospace"
KEYS = [("acc", "accuracy"), ("trunc", "truncated %"), ("untrunc_acc", "untruncated acc"),
        ("mean_tok", "mean tokens"), ("median_tok", "median tokens")]


def load(root, seed, config, dataset):
    path = f"{root}/seed{seed}/{config}/{dataset}.jsonl"
    return {r["idx"]: r for r in map(json.loads, open(path))} if os.path.exists(path) else None


def cell(xs, fmt=".1f"):
    m, s = mean_std(xs)
    return f"{m:{fmt}}" if len(xs) == 1 else f"{m:{fmt}} ± {s:{fmt}}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--dataset", default="MATH-500")
    p.add_argument("--out", default="results/penalty_seeds.md")
    args = p.parse_args()

    summary, paired = [], []
    for q in QUANTS:
        base_cfg, pen_cfg = f"gguf-{q}", f"gguf-{q}{PEN}"
        base = {s: load("results/gguf", s, base_cfg, args.dataset) for s in args.seeds}
        pen = {s: load("results/penalty", s, pen_cfg, args.dataset) for s in args.seeds}
        for cfg, runs in ((base_cfg, base), (pen_cfg, pen)):
            ms = {s: metrics(r, None) for s, r in runs.items() if r}
            if ms:
                summary.append([cfg, ",".join(map(str, ms))] + [cell([m[k] for m in ms.values()]) for k, _ in KEYS])
        seeds = [s for s in args.seeds if base[s] and pen[s]]
        if not seeds:
            continue
        d = {k: [] for k in ("acc", "trunc", "untrunc", "ratio")}
        gained = lost = fixed = new = 0
        for s in seeds:
            b, r = base[s], pen[s]
            assert set(b) == set(r), (q, s)
            mb, mr = metrics(b, None), metrics(r, None)
            d["acc"].append(mr["acc"] - mb["acc"])
            d["trunc"].append(mr["trunc"] - mb["trunc"])
            fin = set(r) - trunc(r) - trunc(b)
            d["untrunc"].append(100 * (sum(r[i]["correct"] for i in fin) - sum(b[i]["correct"] for i in fin)) / len(fin))
            d["ratio"].append(geo([r[i]["output_tokens"] / b[i]["output_tokens"] for i in r]))
            gained += sum(r[i]["correct"] and not b[i]["correct"] for i in r)
            lost += sum(b[i]["correct"] and not r[i]["correct"] for i in r)
            fixed, new = fixed + len(trunc(b) - trunc(r)), new + len(trunc(r) - trunc(b))
        paired.append([q, ",".join(map(str, seeds)), cell(d["acc"], "+.1f"), f"{gained}/{lost} (p={mcnemar_p(gained, lost):.2g})",
                       cell(d["trunc"], "+.1f"), f"{fixed} / {new}", cell(d["untrunc"], "+.1f"), cell(d["ratio"], ".2f")])

    out = [f"# GGUF ± nospace logit penalty (λ=2.0), {args.dataset}, seeds {args.seeds}", "",
           "Mean ± std (sample std) over the finished seeds; no ± when only one seed is finished.", "",
           "## 1. Per run", "",
           table(["config", "seeds"] + [h for _, h in KEYS], summary), "",
           "## 2. Paired, penalty vs no penalty", "",
           "Per-seed deltas (penalty − no penalty), then mean ± std over seeds. Untruncated Δ acc is over problems "
           "neither run truncated. Length ratio = geometric mean of per-problem token ratios. gained/lost and "
           "truncation fixed/new are pooled over seeds.", "",
           table(["quant", "seeds", "Δ acc pp", "gained / lost (McNemar)", "Δ truncated pp", "truncation fixed / new",
                  "untruncated Δ acc pp", "length ratio"], paired), ""]
    open(args.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
