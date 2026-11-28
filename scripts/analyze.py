"""Accuracy vs the paper, truncation, and output length paired against BF16.

Single seed (default): reads results/raw/<config>/<dataset>.jsonl, writes results/analysis.md;
--raw_dir results/full/seed42 --out ... gives the same report for one seed of a multi-seed run.
Multi-seed (--config with `seeds:`, e.g. configs/full.yaml): every metric is computed per seed
(paired length ratios against BF16 of the same seed), then reported as mean ± std over seeds.
Writes the config's `summary` CSV (one row per config × dataset), a <summary>_per_seed.csv,
and <summary>.md.
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics

import plan

# Liu et al. 2025 (arXiv:2504.04823v2) Table 1, DeepSeek-R1-Distill-Qwen-1.5B:
# full test sets (GSM8K 1319, MATH-500 500), mean ± std over 3 seeds.
PAPER = {
    "bf16":        {"GSM8K": (84.5, 1.3), "MATH-500": (84.7, 1.5)},
    "awq-w4g128":  {"GSM8K": (82.7, 0.7), "MATH-500": (81.4, 1.6)},
    "gptq-w4g128": {"GSM8K": (83.3, 0.6), "MATH-500": (83.0, 1.0)},
    "awq-w3g128":  {"GSM8K": (64.5, 1.3), "MATH-500": (48.1, 0.3)},
    "gptq-w3g128": {"GSM8K": (77.8, 0.7), "MATH-500": (75.3, 0.4)},
}
ORDER = list(PAPER)
FLAG_PP = 5.0     # single seed: no per-config std, flag on |Δ| in pp
FLAG_SIGMA = 2.0  # multi-seed: flag on Δ in combined std
NAN = float("nan")


def pct(k, n):
    return 100 * k / n if n else NAN


def se_pp(p, n):
    """Binomial standard error in percentage points."""
    return 100 * math.sqrt(p / 100 * (1 - p / 100) / n)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def metrics(recs, base):
    """recs, base: idx -> record (base = BF16 on the same seed/problems, or None)."""
    rs = list(recs.values())
    n = len(rs)
    tr = [r for r in rs if r["finish_reason"] == "length"]
    ok = [r for r in rs if r["finish_reason"] != "length"]
    toks = [r["output_tokens"] for r in rs]
    m = {
        "n": n,
        "acc": pct(sum(r["correct"] for r in rs), n),
        "trunc": pct(len(tr), n),
        "n_trunc": len(tr),
        "trunc_correct": sum(r["correct"] for r in tr),
        "untrunc_acc": pct(sum(r["correct"] for r in ok), len(ok)),
        "n_untrunc": len(ok),
        "strict_acc": pct(sum(r["correct"] for r in ok), n),
        "mean_tok": statistics.mean(toks),
        "median_tok": statistics.median(toks),
    }
    for key, want in (("c", True), ("w", False)):
        ratios = [] if base is None or base is recs else \
            [recs[i]["output_tokens"] / base[i]["output_tokens"] for i in recs if i in base and recs[i]["correct"] == want]
        m[f"ratio_{key}_n"] = len(ratios)
        m[f"ratio_{key}_med"] = statistics.median(ratios) if ratios else NAN
        m[f"ratio_{key}_gm"] = math.exp(statistics.mean(map(math.log, ratios))) if ratios else NAN
    return m


def load_dir(raw_dir):
    data = {}
    for path in glob.glob(os.path.join(raw_dir, "*", "*.jsonl")):
        cfg = os.path.basename(os.path.dirname(path))
        ds = os.path.splitext(os.path.basename(path))[0]
        data[cfg, ds] = {r["idx"]: r for r in map(json.loads, open(path))}
    return data


def ratio_cell(m, key):
    n = m[f"ratio_{key}_n"]
    return f"{m[f'ratio_{key}_med']:.2f} / {m[f'ratio_{key}_gm']:.2f} (n={n})" if n else "–"


def pilot(raw_dirs, out, title, only_datasets=None):
    data = {}
    for d in raw_dirs:   # several dirs (e.g. GGUF + vLLM of the same seed): first one wins on a name clash
        data = {**load_dir(d), **data}
    datasets = sorted({ds for _, ds in data if not only_datasets or ds in only_datasets})
    names = ORDER + sorted({c for c, _ in data} - set(ORDER))
    keys = [(c, ds) for ds in datasets for c in names if (c, ds) in data]
    M = {k: metrics(data[k], data.get(("bf16", k[1]))) for k in keys}

    sizes = {ds: len(data[c, ds]) for c, ds in keys}
    seeds = sorted({r["seed"] for recs in data.values() for r in recs.values()})
    scope = (f"First {min(sizes.values())} problems per dataset" if len(set(sizes.values())) == 1
             else ", ".join(f"{ds}: first {n}" for ds, n in sizes.items()))
    md = [f"# {title}", "",
          f"{scope}, seed {', '.join(map(str, seeds))}, one sample per problem. "
          "Paper: full test sets, mean ± std over 3 seeds. "
          f"Binomial SE at n={min(sizes.values())} is about {se_pp(85, min(sizes.values())):.1f}–"
          f"{se_pp(50, min(sizes.values())):.1f} pp (accuracy 85–50%); ⚠ marks |Δ| > {FLAG_PP:.0f} pp.", ""]

    rows = []
    for c, ds in keys:
        m = M[c, ds]
        if c not in PAPER:
            rows.append([c, ds, m["n"], f"{m['acc']:.1f} ± {se_pp(m['acc'], m['n']):.1f}", "–", "–"])
            continue
        pm, ps = PAPER[c][ds]
        d = m["acc"] - pm
        rows.append([c, ds, m["n"], f"{m['acc']:.1f} ± {se_pp(m['acc'], m['n']):.1f}", f"{pm:.1f} ± {ps:.1f}",
                     f"{d:+.1f}" + (" **⚠**" if abs(d) > FLAG_PP else "")])
    md += ["## 1. Accuracy vs paper Table 1", "",
           table(["config", "dataset", "n", "ours (± SE)", "paper (± std)", "Δ pp"], rows), ""]

    rows = [[c, ds, f"{m['trunc']:.0f}% ({m['n_trunc']})", f"{m['acc']:.1f}",
             f"{m['untrunc_acc']:.1f} (n={m['n_untrunc']})", f"{m['strict_acc']:.1f}", m["trunc_correct"]]
            for (c, ds), m in M.items()]
    md += ["## 2. Truncation (hit the 32768-token limit)", "",
           "*official* = upstream-compatible grading (truncated text graded like any other: rightmost "
           "`\\boxed{}`, else rightmost number/expression). *untruncated* = accuracy over problems that "
           "finished. *strict* = truncated counted wrong, over all n.", "",
           table(["config", "dataset", "truncation rate", "official acc", "untruncated acc",
                  "strict acc", "truncated but graded correct"], rows), ""]

    rows = [[c, ds, f"{m['mean_tok']:.0f}", f"{m['median_tok']:.0f}",
             *(["–", "–"] if c == "bf16" else [ratio_cell(m, "c"), ratio_cell(m, "w")])]
            for (c, ds), m in M.items()]
    md += ["## 3. Output length", "",
           "Paired ratio = tokens(quantized) / tokens(BF16) on the same problem, shown as "
           "median / geometric mean, split by whether the *quantized* answer is correct. "
           "Both sides are capped at ~32k tokens, which compresses ratios for looping configs.", "",
           table(["config", "dataset", "mean tokens", "median tokens",
                  "ratio, quantized correct", "ratio, quantized wrong"], rows), ""]
    write(out, "\n".join(md))


# metric key, csv/markdown label, format
MULTI = [
    ("acc", "accuracy", ".1f"),
    ("trunc", "truncation rate %", ".1f"),
    ("untrunc_acc", "untruncated accuracy", ".1f"),
    ("strict_acc", "strict accuracy", ".1f"),
    ("mean_tok", "mean tokens", ".0f"),
    ("median_tok", "median tokens", ".0f"),
    ("ratio_c_med", "ratio correct (median)", ".2f"),
    ("ratio_c_gm", "ratio correct (geomean)", ".2f"),
    ("ratio_c_n", "n correct", ".1f"),
    ("ratio_w_med", "ratio wrong (median)", ".2f"),
    ("ratio_w_gm", "ratio wrong (geomean)", ".2f"),
    ("ratio_w_n", "n wrong", ".1f"),
]


def mean_std(xs):
    xs = [x for x in xs if not math.isnan(x)]
    if not xs:
        return NAN, NAN
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else NAN)


def pm(ms, key, fmt):
    m, s = ms[key]
    return "–" if math.isnan(m) else f"{m:{fmt}} ± {s:{fmt}}"


def multi_seed(cfg, runs):
    data = {(r.seed, r.config, r.dataset): {x["idx"]: x for x in map(json.loads, open(r.path))}
            for r in runs if os.path.exists(r.path)}
    seeds = sorted({r.seed for r in runs})
    datasets = list(cfg["datasets"])
    keys = [(c, ds) for ds in datasets for c in cfg["configs"]]
    missing = [r.path for r in runs if not os.path.exists(r.path)]
    if missing:
        print(f"WARNING: {len(missing)} runs missing, aggregating over available seeds:", *missing, sep="\n  ")

    per_seed, agg = [], {}
    for c, ds in keys:
        ms = []
        for s in seeds:
            if (s, c, ds) not in data:
                continue
            m = metrics(data[s, c, ds], data.get((s, "bf16", ds)))
            per_seed.append({"config": c, "dataset": ds, "seed": s, **m})
            ms.append(m)
        if ms:
            agg[c, ds] = {"seeds": len(ms), "n": ms[0]["n"],
                          **{k: mean_std([m[k] for m in ms]) for k, _, _ in MULTI}}

    summary = cfg["summary"]
    with open(summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "dataset", "n", "seeds"] + [f"{k}_{x}" for k, _, _ in MULTI for x in ("mean", "std")])
        for (c, ds), a in agg.items():
            w.writerow([c, ds, a["n"], a["seeds"]] + [round(v, 3) for k, _, _ in MULTI for v in a[k]])
    stem = os.path.splitext(summary)[0]
    with open(f"{stem}_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed[0]))
        w.writeheader()
        w.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in per_seed)

    md = [f"# Full reproduction ({', '.join(f'{d} {n}' for d, n in cfg['datasets'].items())} problems, "
          f"seeds {', '.join(map(str, seeds))})", "",
          "All values are mean ± sample std over seeds; each metric is computed per seed first. "
          f"Per-seed values: `{stem}_per_seed.csv`.", ""]
    rows = []
    for (c, ds), a in agg.items():
        p_m, p_s = PAPER[c][ds]
        d = a["acc"][0] - p_m
        z = d / math.hypot(a["acc"][1], p_s)
        rows.append([c, ds, a["n"], a["seeds"], pm(a, "acc", ".1f"), f"{p_m:.1f} ± {p_s:.1f}",
                     f"{d:+.1f}", f"{z:+.1f}" + (" **⚠**" if abs(z) > FLAG_SIGMA else "")])
    md += ["## Accuracy vs paper Table 1", "",
           "GSM8K here is the first 100 problems; the paper uses all 1319. "
           f"Δ/σ = Δ / √(σ_ours² + σ_paper²); **⚠** marks |Δ/σ| > {FLAG_SIGMA:g}.", "",
           table(["config", "dataset", "n", "seeds", "ours", "paper", "Δ pp", "Δ/σ"], rows), ""]
    rows = [[c, ds, pm(a, "trunc", ".1f"), pm(a, "acc", ".1f"), pm(a, "untrunc_acc", ".1f"),
             pm(a, "strict_acc", ".1f")] for (c, ds), a in agg.items()]
    md += ["## Truncation", "",
           "*official* = upstream-compatible grading; *untruncated* = accuracy over problems that finished; "
           "*strict* = truncated counted wrong.", "",
           table(["config", "dataset", "truncation rate %", "official acc", "untruncated acc", "strict acc"], rows), ""]
    rows = [[c, ds, pm(a, "mean_tok", ".0f"), pm(a, "median_tok", ".0f"),
             *(["–"] * 4 if c == "bf16" else
               [pm(a, "ratio_c_med", ".2f"), pm(a, "ratio_c_gm", ".2f"),
                pm(a, "ratio_w_med", ".2f"), pm(a, "ratio_w_gm", ".2f")])]
            for (c, ds), a in agg.items()]
    md += ["## Output length", "",
           "Paired ratio = tokens(quantized) / tokens(BF16) on the same problem and seed, split by whether "
           "the quantized answer is correct; median and geometric mean per seed, then mean ± std over seeds.", "",
           table(["config", "dataset", "mean tokens", "median tokens", "ratio correct (median)",
                  "ratio correct (geomean)", "ratio wrong (median)", "ratio wrong (geomean)"], rows), ""]
    write(f"{stem}.md", "\n".join(md))
    print(f"wrote {summary}, {stem}_per_seed.csv, {stem}.md")


def write(path, text):
    with open(path, "w") as f:
        f.write(text)
    print(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="multi-seed eval config (configs/full.yaml)")
    p.add_argument("--raw_dir", nargs="+", default=["results/raw"],
                   help="single-seed input dir(s); length ratios pair against the `bf16` config found there")
    p.add_argument("--datasets", nargs="*", help="single-seed mode: only these datasets")
    p.add_argument("--out", default="results/analysis.md", help="pilot mode output")
    p.add_argument("--title", default="Pilot analysis", help="pilot mode heading")
    args = p.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    if args.config:
        cfg, runs = plan.load(args.config)
        if len({r.seed for r in runs}) > 1:
            return multi_seed(cfg, runs)
    pilot(args.raw_dir, args.out, args.title, args.datasets)


if __name__ == "__main__":
    main()
