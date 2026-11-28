"""7B vs 1.5B GGUF on the same problems: every run in --dirs, restricted to the problems all 7B runs cover.

Default: results/7b/seed42 (first 200 MATH-500 problems) and results/gguf/seed42 (all 500, cut to those 200).
"""
import argparse

from analyze import load_dir, metrics, se_pp, table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", default=["results/7b/seed42", "results/gguf/seed42"])
    p.add_argument("--dataset", default="MATH-500")
    p.add_argument("--out", default="results/7b.md")
    args = p.parse_args()

    runs = [(c, recs) for d in args.dirs for (c, ds), recs in sorted(load_dir(d).items()) if ds == args.dataset]
    first = load_dir(args.dirs[0])
    idx = set.intersection(*(set(recs) for (c, ds), recs in first.items() if ds == args.dataset))
    rows = []
    for c, recs in runs:
        if not idx <= set(recs):
            continue
        m = metrics({i: recs[i] for i in idx}, None)
        rows.append([c, f"{m['acc']:.1f}", f"{m['trunc']:.1f}% ({m['n_trunc']})",
                     f"{m['untrunc_acc']:.1f} (n={m['n_untrunc']})", f"{m['mean_tok']:.0f}", f"{m['median_tok']:.0f}"])
    out = [f"# 7B vs 1.5B, llama.cpp GGUF, {args.dataset}, seed 42", "",
           f"Same {len(idx)} problems (those covered by every run in {args.dirs[0]}), 32k cap, same server and sampling. "
           f"Binomial SE at n={len(idx)} is about {se_pp(85, len(idx)):.1f}–{se_pp(60, len(idx)):.1f} pp.", "",
           table(["config", "accuracy", "truncated", "untruncated acc", "mean tokens", "median tokens"], rows), ""]
    open(args.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
