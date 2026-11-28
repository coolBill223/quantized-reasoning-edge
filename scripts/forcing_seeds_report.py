"""Budget forcing vs plain truncation over seeds: mean ± std over the finished seeds per quant and budget.

Forcing: results/forcing/seed<S>/gguf-<q>+force<k>k (prefixes from results/gguf/seed<S>/gguf-<q>, see
forcing_report.py, which has the per-seed paired details). Truncation: budget.py's offline simulation of
that 32k run at cap B. A (quant, budget) row uses the seeds where both are finished.
"""
import argparse
import json
import math
import os

from transformers import AutoTokenizer

from analyze import mean_std, table
from budget import answer_token, simulate

QUANTS = ["bf16", "q4_k_m", "q3_k_m"]


def load(path):
    return {r["idx"]: r for r in map(json.loads, open(path))} if os.path.exists(path) else None


def cell(xs, fmt):
    m, s = mean_std(xs)
    return f"{m:{fmt}}" if len(xs) == 1 else f"{m:{fmt}} ± {s:{fmt}}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--budgets", type=int, nargs="+", default=[4, 6, 8, 12, 16], help="in k tokens")
    p.add_argument("--tokenizer", default="modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--dataset", default="MATH-500")
    p.add_argument("--out", default="results/forcing_seeds.md")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = []
    for q in QUANTS:
        base = {s: load(f"results/gguf/seed{s}/gguf-{q}/{args.dataset}.jsonl") for s in args.seeds}
        for b in (b for b in base.values() if b):
            for r in b.values():
                r["answer_tok"] = answer_token(tok, r) if r["correct"] else math.inf
        for k in args.budgets:
            budget, v = k * 1024, {key: [] for key in ("sim", "acc", "rescued", "lost", "sim_tok", "tok")}
            seeds = []
            for s in args.seeds:
                f = load(f"results/forcing/seed{s}/gguf-{q}+force{k}k/{args.dataset}.jsonl")
                if not (f and base[s]):
                    continue
                seeds.append(s)
                n = len(f)
                sim = simulate(list(base[s].values()), budget)
                sim_ok = {i for i, r in base[s].items() if r["correct"] and r["answer_tok"] <= budget}
                ok = {i for i, r in f.items() if r["correct"]}
                v["sim"].append(sim["acc"])
                v["acc"].append(100 * len(ok) / n)
                v["rescued"].append(len(ok - sim_ok))
                v["lost"].append(len(sim_ok - ok))
                v["sim_tok"].append(sim["total_tok"] / 1e6)
                v["tok"].append(sum(r["output_tokens"] for r in f.values()) / 1e6)
            if seeds:
                rows.append([f"gguf-{q}", f"{k}k", ",".join(map(str, seeds)), cell(v["sim"], ".1f"), cell(v["acc"], ".1f"),
                             cell([a - b for a, b in zip(v["acc"], v["sim"])], "+.1f"),
                             f"{cell(v['rescued'], '.1f')} / {cell(v['lost'], '.1f')}",
                             cell(v["sim_tok"], ".3f"), cell(v["tok"], ".3f")])

    out = [f"# Budget forcing vs truncation over seeds, llama.cpp GGUF, {args.dataset}", "",
           "Mean ± std (sample std) over the seeds listed; no ± for a single seed. *rescued / lost* = problems per "
           "seed wrong→right / right→wrong going from truncation to forcing (same prefixes). Mtok = total output "
           "tokens over the 500 problems.", "",
           table(["quant", "budget", "seeds", "acc, truncation", "acc, forcing", "Δ pp", "rescued / lost",
                  "Mtok, truncation", "Mtok, forcing"], rows), ""]
    open(args.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
