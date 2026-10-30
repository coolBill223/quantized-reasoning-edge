"""Pilot analysis: accuracy vs the paper, truncation, and output length paired against BF16.

Reads results/raw/<config>/<dataset>.jsonl, writes results/analysis.md (also printed).
"""
import argparse
import glob
import json
import math
import os
import statistics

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
FLAG_PP = 5.0


def pct(k, n):
    return 100 * k / n if n else float("nan")


def se_pp(p, n):
    """Binomial standard error in percentage points."""
    return 100 * math.sqrt(p / 100 * (1 - p / 100) / n)


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", default="results/raw")
    p.add_argument("--out", default="results/analysis.md")
    args = p.parse_args()

    data = {}
    for path in glob.glob(os.path.join(args.raw_dir, "*", "*.jsonl")):
        cfg = os.path.basename(os.path.dirname(path))
        ds = os.path.splitext(os.path.basename(path))[0]
        data[cfg, ds] = {r["idx"]: r for r in map(json.loads, open(path))}
    datasets = sorted({ds for _, ds in data})
    keys = [(c, ds) for ds in datasets for c in ORDER if (c, ds) in data]

    md = ["# Pilot analysis", "",
          "First 100 problems per dataset, seed 42, one sample per problem. "
          "Paper: full test sets, mean ± std over 3 seeds. "
          f"Binomial SE at n=100 is about 3–5 pp, so |Δ| > {FLAG_PP:.0f} pp is ~1–1.5 SE, not by itself significant.", ""]

    # 1. accuracy vs paper
    rows = []
    for c, ds in keys:
        recs = data[c, ds].values()
        n = len(recs)
        acc = pct(sum(r["correct"] for r in recs), n)
        pm, ps = PAPER[c][ds]
        d = acc - pm
        rows.append([c, ds, n, f"{acc:.1f} ± {se_pp(acc, n):.1f}", f"{pm:.1f} ± {ps:.1f}",
                     f"{d:+.1f}" + (" **⚠**" if abs(d) > FLAG_PP else "")])
    md += ["## 1. Accuracy vs paper Table 1", "",
           table(["config", "dataset", "n", "ours (± SE)", "paper (± std)", "Δ pp"], rows), ""]

    # 2. truncation
    rows = []
    for c, ds in keys:
        recs = list(data[c, ds].values())
        n = len(recs)
        tr = [r for r in recs if r["finish_reason"] == "length"]
        ok = [r for r in recs if r["finish_reason"] != "length"]
        rows.append([c, ds, f"{pct(len(tr), n):.0f}% ({len(tr)})",
                     f"{pct(sum(r['correct'] for r in recs), n):.1f}",
                     f"{pct(sum(r['correct'] for r in ok), len(ok)):.1f} (n={len(ok)})",
                     f"{pct(sum(r['correct'] for r in ok), n):.1f}",
                     sum(r["correct"] for r in tr)])
    md += ["## 2. Truncation (hit the 32768-token limit)", "",
           "*official* = upstream-compatible grading (truncated text graded like any other: rightmost "
           "`\\boxed{}`, else rightmost number/expression). *untruncated* = accuracy over problems that "
           "finished. *strict* = truncated counted wrong, over all n.", "",
           table(["config", "dataset", "truncation rate", "official acc", "untruncated acc",
                  "strict acc", "truncated but graded correct"], rows), ""]

    # 3. output length
    rows = []
    for c, ds in keys:
        recs = data[c, ds]
        toks = [r["output_tokens"] for r in recs.values()]
        row = [c, ds, f"{statistics.mean(toks):.0f}", f"{statistics.median(toks):.0f}"]
        base = data.get(("bf16", ds))
        if c == "bf16" or base is None:
            row += ["–", "–"]
        else:
            for want in (True, False):
                ratios = [recs[i]["output_tokens"] / base[i]["output_tokens"]
                          for i in recs if i in base and recs[i]["correct"] == want]
                row.append(f"{statistics.median(ratios):.2f} / {math.exp(statistics.mean(map(math.log, ratios))):.2f}"
                           f" (n={len(ratios)})" if ratios else "–")
        rows.append(row)
    md += ["## 3. Output length", "",
           "Paired ratio = tokens(quantized) / tokens(BF16) on the same problem, shown as "
           "median / geometric mean, split by whether the *quantized* answer is correct. "
           "Both sides are capped at ~32k tokens, which compresses ratios for looping configs.", "",
           table(["config", "dataset", "mean tokens", "median tokens",
                  "ratio, quantized correct", "ratio, quantized wrong"], rows), ""]

    text = "\n".join(md)
    with open(args.out, "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
