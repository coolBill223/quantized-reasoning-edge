"""Budget forcing (configs/forcing.yaml) vs plain truncation at the same budget.

A forcing config is named <base>+force<k>k (<base> may itself contain "+", e.g. a penalty run) and was built from the first B tokens of <base> in
--base_dir. Truncation = budget.py's offline simulation of <base> at cap B (correct only if the
final answer ends within B tokens). Both see the same prefixes, so per problem: *rescued* =
wrong under truncation, right with forcing; *lost* = the reverse (the forced answer replaced a
correct one already in the prefix). A run without --prefix_from (name ending in -fresh) generated
its own prefixes, so its per-problem columns are not a paired comparison.
"""
import argparse
import math
import os
import re

from transformers import AutoTokenizer

from analyze import load_dir, table
from budget import answer_token, simulate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", default="results/forcing/seed42")
    p.add_argument("--base_dir", default="results/gguf/seed42")
    p.add_argument("--tokenizer", default="modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--dataset", default="MATH-500")
    p.add_argument("--out", default="results/forcing.md")
    args = p.parse_args()

    runs, bases = load_dir(args.raw_dir), load_dir(args.base_dir)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    key = lambda c: (lambda m: (m.group(1), int(m.group(2))))(re.match(r"(.+)\+force(\d+)k", c))
    rows = []
    for c in sorted((c for c, ds in runs if ds == args.dataset), key=key):
        base_name, k = key(c)
        budget = k * 1024
        recs = runs[c, args.dataset]
        base = {i: bases[base_name, args.dataset][i] for i in recs}   # a dry run covers the first N problems
        for r in base.values():
            r.setdefault("answer_tok", answer_token(tok, r) if r["correct"] else math.inf)
        sim = simulate(list(base.values()), budget)
        sim_ok = {i for i, r in base.items() if r["correct"] and r["answer_tok"] <= budget}
        ok = {i for i, r in recs.items() if r["correct"]}
        forced = [r for r in recs.values() if r.get("forced")]
        closed = sum(r["closed"] for r in forced)
        n = len(recs)
        total = sum(r["output_tokens"] for r in recs.values())
        rows.append([c, f"{k}k", f"{sim['acc']:.1f}", f"{100 * len(ok) / n:.1f}",
                     f"{100 * (len(ok) - len(sim_ok)) / n:+.1f}",
                     f"{len(forced)}", f"{len(ok - sim_ok)} / {len(sim_ok - ok)}",
                     f"{100 * sum(r['correct'] for r in forced) / len(forced):.1f}" if forced else "–",
                     f"{closed}/{len(forced)}",
                     f"{sim['total_tok'] / 1e6:.3f}", f"{total / 1e6:.3f}"])

    seed = os.path.basename(os.path.normpath(args.raw_dir)).removeprefix("seed")
    out = [f"# Budget forcing vs truncation, llama.cpp GGUF, {args.dataset}, seed {seed}", "",
           "At budget B the output is not cut: `\\n</think>\\n\\nThe final answer is \\boxed{` is appended (without "
           "`</think>` if it was already emitted) and the model writes ≤ 64 more tokens. The first B tokens are those "
           f"of the 32k run ({args.base_dir}), so *truncation* (offline: correct only if the final answer ends "
           "within B) and *forcing* see identical prefixes. *rescued / lost* = problems wrong→right / right→wrong "
           "going from truncation to forcing. *closed* = forced continuations that completed the `\\boxed{}`. "
           "Total tokens include the forced string and continuation.", "",
           table(["config", "budget", "acc, truncation", "acc, forcing", "Δ pp", "forced (hit B)",
                  "rescued / lost", "acc among forced", "closed", "Mtok, truncation", "Mtok, forcing"], rows), ""]
    open(args.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
