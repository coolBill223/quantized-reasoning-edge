"""Grade eval_power.py outputs and summarize accuracy, tokens, time and energy.

Grading is the workstation's (scripts/generate.py grade(): math_verify, LaTeX gold, boxed-first prediction).
Needs `pip install math-verify==0.9.0` (pulls latex2sympy2_extended, sympy, antlr4 runtime); run it on the
Jetson or copy the results back. Fills correct / extracted_answer / gold in place, so scripts/analyze.py and
the other workstation reports read the files unchanged, and writes a summary table (--out).
  python3 grade.py results/*/MATH-500.jsonl --out results/summary.md \
      --compare DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-MAXN_SUPER:DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k-MAXN_SUPER \
      --compare DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-MAXN_SUPER:DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-32k-MAXN_SUPER \
      --compare DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-force8k:DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M-32k \
      --compare DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-25W:DeepSeek-R1-Distill-Qwen-7B-Q4_K_M-force8k-MAXN_SUPER
--compare A:B adds a paired accuracy comparison of configs A and B (same problems): problems only A / only B solves
and the exact two-sided McNemar (binomial) p value, as in scripts/penalty_report.py.
"""
import argparse
import json
import math
import os
import statistics


def grade(gold, prediction):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    pred_cfg = (ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0))
    gold_parsed = parse(gold, extraction_config=(LatexExtractionConfig(),), fallback_mode="first_match")
    pred_parsed = parse(prediction, extraction_config=pred_cfg, fallback_mode="first_match")
    correct = bool(gold_parsed) and bool(pred_parsed) and verify(gold_parsed, pred_parsed, float_rounding=5)
    return correct, (str(pred_parsed[-1]) if pred_parsed else None), (str(gold_parsed[-1]) if gold_parsed else None)


def summarize(name, recs):
    n = len(recs)
    tok = [r["output_tokens"] for r in recs]
    lat = [r["latency_s"] for r in recs]
    e = [r["energy_J"].get("total", 0) for r in recs]
    net = [r["energy_net_J"].get("total", 0) for r in recs] if all(r.get("energy_net_J") for r in recs) else None
    # wall h: first start to last end; for a run resumed after a gap (> 10 min between problems) the busy time
    # (sum of latency_s) with a dagger; offline estimates (t_start copied from the source run) get "–"
    srt = sorted(recs, key=lambda r: r["t_start"])
    gap = max([b["t_start"] - a["t_end"] for a, b in zip(srt, srt[1:])], default=0)
    if any(r.get("offline") for r in recs):
        wall_h = "–"
    elif gap > 600:
        wall_h = f"{sum(lat) / 3600:.2f}†"
    else:
        wall_h = f"{(srt[-1]['t_end'] - srt[0]['t_start']) / 3600:.2f}"
    dec = [r["timings"]["predicted_per_second"] for r in recs if r.get("timings")]
    acc = 100 * sum(r["correct"] for r in recs) / n
    nc = max(1, sum(r["correct"] for r in recs))
    return [name, str(n), f"{acc:.1f}", f"{100 * sum(r['finish_reason'] == 'length' for r in recs) / n:.1f}",
            f"{sum(r.get('forced', False) for r in recs)}", f"{statistics.mean(tok):.0f}", f"{statistics.median(tok):.0f}",
            f"{statistics.mean(lat):.1f}", wall_h, f"{statistics.median(dec):.1f}" if dec else "–",
            f"{statistics.mean(e):.0f}", f"{statistics.mean(net):.0f}" if net else "–",
            f"{1000 * sum(e) / sum(tok):.1f}", f"{1000 * sum(net) / sum(tok):.1f}" if net else "–",
            f"{sum(e) / sum(lat):.1f}", f"{sum(e) / nc:.0f}", f"{sum(net) / nc:.0f}" if net else "–"]


def mcnemar_p(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def compare(name_a, name_b, by_name):
    a = {r["idx"]: r["correct"] for r in by_name[name_a]}
    b = {r["idx"]: r["correct"] for r in by_name[name_b]}
    if set(a) != set(b):
        raise SystemExit(f"--compare {name_a}:{name_b}: different problem sets")
    only_a = sum(a[i] and not b[i] for i in a)
    only_b = sum(b[i] and not a[i] for i in a)
    both = sum(a[i] and b[i] for i in a)
    d = 100 * (sum(a.values()) - sum(b.values())) / len(a)
    return [name_a, name_b, str(len(a)), f"{d:+.1f}", str(only_a), str(only_b), str(both), f"{mcnemar_p(only_a, only_b):.4f}"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--out", default=None, help="summary markdown")
    p.add_argument("--compare", action="append", default=[], metavar="A:B", help="paired McNemar of config A vs B")
    args = p.parse_args()

    rows, by_name = [], {}
    for path in args.files:
        recs = [json.loads(line) for line in open(path)]
        for r in recs:
            r["correct"], r["extracted_answer"], r["gold"] = grade(r["gold_text"], r["output"])
        with open(path + ".tmp", "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        name = os.path.basename(os.path.dirname(path))
        by_name[name] = recs
        rows.append(summarize(name, recs))

    head = ["config", "n", "acc %", "trunc %", "forced", "mean tok", "median tok", "mean s/problem", "wall h",
            "decode tok/s (median)", "J/problem", "net J/problem", "gross mJ/token", "net mJ/token", "mean W (gross)",
            "gross J/correct", "net J/correct"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    text = "\n".join(["# Jetson MATH-500: accuracy, time and energy", "",
                      "Energy = integral of tegrastats total power (VDD_IN, or the sum of rails without it) over each "
                      "problem's start-end (gross); net = gross minus idle power (measure_idle.py) x busy time, – without an idle "
                      "measurement. Mean W (gross) = gross energy / busy time. wall h: – for offline estimates; † = run resumed after "
                      "a gap, busy time (sum of latency_s) instead of wall clock.", ""] + md + [""])
    if args.compare:
        ch = ["A", "B", "n", "Δ acc pp (A−B)", "only A correct", "only B correct", "both correct", "McNemar p (exact)"]
        cm = [compare(*c.split(":"), by_name) for c in args.compare]
        text += "\n".join(["", "## Paired comparisons", "",
                            "Same problems (idx). McNemar exact two-sided binomial test on the discordant pairs.", "",
                            "| " + " | ".join(ch) + " |", "|" + "---|" * len(ch)] +
                           ["| " + " | ".join(r) + " |" for r in cm] + [""])
    print(text)
    if args.out:
        open(args.out, "w").write(text)


if __name__ == "__main__":
    main()
