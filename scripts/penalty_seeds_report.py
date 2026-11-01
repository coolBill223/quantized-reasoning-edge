"""Q3_K_M with vs without the nospace logit penalty over seeds 42-44 (mean ± std over the seeds present).

No penalty: results/gguf/seed<S>/gguf-q3_k_m; penalty: results/penalty/seed<S>/gguf-q3_k_m+pen2.0-nospace.
A seed is used for a row only if that run is finished; the seeds column says which ones.
"""
import argparse
import os
import statistics

from analyze import load_dir, metrics, table

RUNS = {"gguf-q3_k_m": "results/gguf", "gguf-q3_k_m+pen2.0-nospace": "results/penalty"}
KEYS = [("acc", "accuracy"), ("trunc", "truncated %"), ("untrunc_acc", "untruncated acc"),
        ("mean_tok", "mean tokens"), ("median_tok", "median tokens")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--dataset", default="MATH-500")
    p.add_argument("--out", default="results/penalty_seeds.md")
    args = p.parse_args()

    rows = []
    for config, root in RUNS.items():
        per_seed = {}
        for s in args.seeds:
            d = f"{root}/seed{s}"
            if os.path.exists(f"{d}/{config}/{args.dataset}.jsonl"):
                per_seed[s] = metrics(load_dir(d)[config, args.dataset], None)
        if not per_seed:
            continue
        cell = lambda k: (lambda xs: f"{statistics.mean(xs):.1f} ± {statistics.stdev(xs):.1f}" if len(xs) > 1
                          else f"{xs[0]:.1f}")([m[k] for m in per_seed.values()])
        rows.append([config, ",".join(map(str, per_seed))] + [cell(k) for k, _ in KEYS])
        for s, m in per_seed.items():
            rows.append([f"  seed {s}", ""] + [f"{m[k]:.1f}" for k, _ in KEYS])

    out = [f"# Q3_K_M ± nospace logit penalty (λ=2.0), {args.dataset}, seeds {args.seeds}", "",
           "Mean ± std (sample std) over the finished seeds, then each seed.", "",
           table(["config", "seeds"] + [h for _, h in KEYS], rows), ""]
    open(args.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
