"""Compare logit-penalty runs (configs/penalty.yaml) with the same GGUF model without penalty.

A penalty config is named <base>+<anything>, e.g. gguf-q3_k_m+pen2.0; its baseline is <base>
in --base_dir (results/gguf/seed42), same seed and problems. Reports accuracy (McNemar on the
paired problems), truncation (Fisher exact), untruncated accuracy, mean/median length, the paired
length ratio penalty/base, and how often the markers still occur.
"""
import argparse
import math
import os
import statistics

from transformers import AutoTokenizer

from analyze import load_dir, metrics, table
from markers import marker_ids


def mcnemar_p(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def fisher_p(a, n1, b, n2):
    k, n = a + b, n1 + n2
    pr = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(n, k)
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, k - n2), min(k, n1) + 1) if pr(x) <= p0 * (1 + 1e-9)))


def geo(xs):
    return math.exp(statistics.mean(map(math.log, xs))) if xs else float("nan")


def trunc(recs):
    return {i for i, r in recs.items() if r["finish_reason"] == "length"}


def marker_rate(recs, tokenizer, ids):
    """Markers per 1k output tokens (retokenized text)."""
    n = hits = 0
    for r in recs.values():
        t = tokenizer(r["output"], add_special_tokens=False).input_ids
        n += len(t)
        hits += sum(i in ids for i in t)
    return 1000 * hits / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", default="results/penalty/seed42")
    p.add_argument("--base_dir", default="results/gguf/seed42")
    p.add_argument("--tokenizer", default="modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--dataset", default="MATH-500")
    p.add_argument("--out", default="results/penalty.md")
    args = p.parse_args()

    runs, bases = load_dir(args.raw_dir), load_dir(args.base_dir)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    all_ids, _ = marker_ids(tok, "paper+nospace")
    paper_ids, _ = marker_ids(tok, "paper")
    nospace_ids = set(all_ids) - set(paper_ids)

    names = sorted(c for c, ds in runs if ds == args.dataset)
    main_rows, pair_rows = [], []
    for base_name in sorted({c.split("+")[0] for c in names}):
        base = bases[base_name, args.dataset]
        mb = metrics(base, None)
        rate = lambda recs: (f"{marker_rate(recs, tok, paper_ids):.1f} / {marker_rate(recs, tok, nospace_ids):.1f}")
        main_rows.append([base_name, "–", f"{mb['acc']:.1f}", f"{mb['trunc']:.1f}% ({mb['n_trunc']})",
                          f"{mb['untrunc_acc']:.1f} (n={mb['n_untrunc']})", f"{mb['mean_tok']:.0f}",
                          f"{mb['median_tok']:.0f}", rate(base)])
        for c in [c for c in names if c.split("+")[0] == base_name]:
            recs = runs[c, args.dataset]
            assert set(recs) == set(base), c
            m = metrics(recs, None)
            main_rows.append([c, f"{m['acc'] - mb['acc']:+.1f}", f"{m['acc']:.1f}",
                              f"{m['trunc']:.1f}% ({m['n_trunc']})", f"{m['untrunc_acc']:.1f} (n={m['n_untrunc']})",
                              f"{m['mean_tok']:.0f}", f"{m['median_tok']:.0f}", rate(recs)])
            lost = sum(base[i]["correct"] and not recs[i]["correct"] for i in recs)
            gained = sum(recs[i]["correct"] and not base[i]["correct"] for i in recs)
            ratio = lambda keep: geo([recs[i]["output_tokens"] / base[i]["output_tokens"] for i in recs if keep(i)])
            both = lambda i: recs[i]["correct"] and base[i]["correct"]
            fin = set(recs) - trunc(recs) - trunc(base)
            d_fin = 100 * (sum(recs[i]["correct"] for i in fin) - sum(base[i]["correct"] for i in fin)) / len(fin)
            pair_rows.append([c, f"{gained}/{lost} (p={mcnemar_p(gained, lost):.2g})",
                              f"{fisher_p(m['n_trunc'], m['n'], mb['n_trunc'], mb['n']):.2g}",
                              f"{ratio(lambda i: True):.2f}", f"{ratio(both):.2f} (n={sum(map(both, recs))})",
                              f"{d_fin:+.1f} (n={len(fin)})", f"{len(trunc(base) - trunc(recs))} / {len(trunc(recs) - trunc(base))}"])

    seed = os.path.basename(os.path.normpath(args.raw_dir)).removeprefix("seed")
    out = [f"# Overthinking-marker logit penalty (arXiv:2606.00206) on llama.cpp GGUF, {args.dataset}, seed {seed}", "",
           f"Penalty runs vs the same GGUF without penalty ({args.base_dir}): same seed, problems, sampling. "
           "`paper` = the paper's 50 leading-space markers (49: \" recheck\" is two tokens); `nospace` additionally "
           "penalizes the no-space capitalized forms (\"Wait\", \"But\", \"Alternatively\", ... at paragraph start), "
           "our extension. Markers per 1k tokens counted on retokenized output.", "",
           "## 1. Summary", "",
           table(["config", "Δ acc pp", "accuracy", "truncated", "untruncated acc", "mean tokens", "median tokens",
                  "markers / 1k tok (paper / nospace-only)"], main_rows), "",
           "## 2. Paired vs no penalty", "",
           "Length ratio = geometric mean of tokens(penalty) / tokens(base) per problem. Untruncated Δ acc is over "
           "problems neither run truncated.", "",
           table(["config", "gained / lost (McNemar)", "truncation Fisher p", "length ratio, all",
                  "length ratio, both correct", "untruncated Δ acc pp", "truncation fixed / new"], pair_rows), ""]
    open(args.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
