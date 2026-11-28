"""Answer-convergence early stopping (convergence.py) vs budget forcing, offline on the GGUF 32k runs.

For bf16 / q4_k_m / q3_k_m over seeds 42-44: accuracy and total tokens of the 32k run, of budget forcing at
8k / 16k (results/forcing), of convergence stopping (detector strict / broad, k = 2, 3), and of convergence
stopping capped by forcing (stop at convergence if it comes before B tokens, else the forcing result at B).
Mean ± std over seeds. Diagnostics: how often stopping fires, where, and whether the stopped answer agrees
with the answer the full run gave.
"""
import argparse
import bisect
import json
import os

from datasets import load_dataset
from transformers import AutoTokenizer

from analyze import mean_std, table
from convergence import FORCE, norm, same, statements, stop_point
from generate import DATASETS, gold_text, grade

QUANTS = ["bf16", "q4_k_m", "q3_k_m"]
VARIANTS = [(kind, k) for kind in ("strict", "broad") for k in (2, 3)]
BUDGETS = [8, 16]


def load(path):
    return {r["idx"]: r for r in map(json.loads, open(path))} if os.path.exists(path) else None


def cell(xs, fmt):
    m, s = mean_std(xs)
    return f"{m:{fmt}}" if len(xs) == 1 else f"{m:{fmt}} ± {s:{fmt}}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--tokenizer", default="modelzoo/DeepSeek-R1/DeepSeek-R1-Distill-Qwen-1.5B")
    p.add_argument("--dataset", default="MATH-500")
    p.add_argument("--out", default="results/convergence.md")
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    path, kwargs, _ = DATASETS[args.dataset]
    golds = [gold_text(args.dataset, row) for row in load_dataset(path, **kwargs)]
    n_force = len(tok(FORCE, add_special_tokens=False).input_ids)

    main_rows, combo_rows, diag_rows = [], [], []
    for q in QUANTS:
        # per method: per seed (acc %, Mtok)
        res = {m: [] for m in ["32k"] + [f"force {b}k" for b in BUDGETS] + VARIANTS
               + [(v, b) for v in VARIANTS for b in BUDGETS]}
        diag = {v: {"fired": [], "pos": [], "agree": [], "acc_stop": [], "acc_full": [], "saved": []} for v in VARIANTS}
        seeds = []
        for s in args.seeds:
            base = load(f"results/gguf/seed{s}/gguf-{q}/{args.dataset}.jsonl")
            forced = {b: load(f"results/forcing/seed{s}/gguf-{q}+force{b}k/{args.dataset}.jsonl") for b in BUDGETS}
            if not base or not all(forced.values()):
                continue
            seeds.append(s)
            n = len(base)
            res["32k"].append((100 * sum(r["correct"] for r in base.values()) / n,
                               sum(r["output_tokens"] for r in base.values()) / 1e6))
            for b in BUDGETS:
                f = forced[b]
                res[f"force {b}k"].append((100 * sum(r["correct"] for r in f.values()) / n,
                                           sum(r["output_tokens"] for r in f.values()) / 1e6))
            # stop point per record and variant: (correct, tokens) or None
            stops = {v: {} for v in VARIANTS}
            for i, r in base.items():
                enc = tok(r["output"], add_special_tokens=False, return_offsets_mapping=True)
                starts = [a for a, _ in enc["offset_mapping"]]
                st = {kind: statements(r["output"], kind) for kind in ("strict", "broad")}
                for kind, k in VARIANTS:
                    sp = stop_point(st[kind], k)
                    if sp:
                        ans, end = sp
                        t = bisect.bisect_left(starts, end) + n_force + len(tok(ans + "}", add_special_tokens=False).input_ids)
                        if t < r["output_tokens"]:
                            ok = grade(args.dataset, golds[i], f"\\boxed{{{ans}}}")[0]
                            agree = bool(r["extracted_answer"] and norm(r["extracted_answer"]) and same(ans, r["extracted_answer"]))
                            stops[kind, k][i] = (ok, t, end / max(1, len(r["output"].split("</think>")[0])), agree)
            for v in VARIANTS:
                sv = stops[v]
                res[v].append((100 * sum(sv[i][0] if i in sv else r["correct"] for i, r in base.items()) / n,
                               sum(sv[i][1] if i in sv else r["output_tokens"] for i, r in base.items()) / 1e6))
                for b in BUDGETS:
                    f, B = forced[b], b * 1024
                    use = lambda i: i in sv and sv[i][1] <= B
                    res[v, b].append((100 * sum(sv[i][0] if use(i) else f[i]["correct"] for i in base) / n,
                                      sum(sv[i][1] if use(i) else f[i]["output_tokens"] for i in base) / 1e6))
                d = diag[v]
                d["fired"].append(100 * len(sv) / n)
                if sv:
                    d["pos"].append(100 * sum(x[2] for x in sv.values()) / len(sv))
                    d["agree"].append(100 * sum(x[3] for x in sv.values()) / len(sv))
                    d["acc_stop"].append(100 * sum(x[0] for x in sv.values()) / len(sv))
                    d["acc_full"].append(100 * sum(base[i]["correct"] for i in sv) / len(sv))
                    d["saved"].append(100 * sum(base[i]["output_tokens"] - sv[i][1] for i in sv)
                                      / sum(r["output_tokens"] for r in base.values()))
        if not seeds:
            continue
        sd = ",".join(map(str, seeds))
        label = lambda m: m if isinstance(m, str) else f"converge {m[0]} k={m[1]}"
        for m in ["32k"] + [f"force {b}k" for b in BUDGETS] + VARIANTS:
            main_rows.append([f"gguf-{q}", label(m), sd, cell([a for a, _ in res[m]], ".1f"), cell([t for _, t in res[m]], ".3f")])
        for v in VARIANTS:
            for b in BUDGETS:
                combo_rows.append([f"gguf-{q}", f"{label(v)} + force {b}k", sd, cell([a for a, _ in res[v, b]], ".1f"),
                                   cell([t for _, t in res[v, b]], ".3f"),
                                   cell([a - fa for (a, _), (fa, _) in zip(res[v, b], res[f"force {b}k"])], "+.1f"),
                                   cell([100 * (t / ft - 1) for (_, t), (_, ft) in zip(res[v, b], res[f"force {b}k"])], "+.0f")])
            d = diag[v]
            diag_rows.append([f"gguf-{q}", label(v), cell(d["fired"], ".1f"), cell(d["pos"], ".0f") if d["pos"] else "–",
                              cell(d["agree"], ".1f") if d["agree"] else "–",
                              f"{cell(d['acc_stop'], '.1f')} vs {cell(d['acc_full'], '.1f')}" if d["acc_stop"] else "–",
                              cell(d["saved"], ".1f") if d["saved"] else "–"])

    out = [f"# Answer-convergence early stopping vs budget forcing, llama.cpp GGUF, {args.dataset}", "",
           "Offline on the 32k runs (results/gguf). *converge D k*: stop at the first point in the thinking where one "
           "answer has been stated k+1 times (first statement + k repeats) by detector D (strict: `\\boxed{}` and "
           "\"answer is …\"; broad: also paragraph-initial \"So/Therefore/Thus/Hence … is/= …\"), then output it "
           "(cost: tokens so far + forced answer string + answer). Problems where it never fires keep the 32k output. "
           "Mean ± std over seeds; Mtok = total output tokens over the 500 problems.", "",
           "## 1. Accuracy and tokens", "",
           table(["quant", "method", "seeds", "accuracy", "Mtok"], main_rows), "",
           "## 2. Convergence stopping capped by budget forcing", "",
           "Stop at convergence if it comes within B tokens, otherwise the budget-forcing result at B. Δ vs forcing "
           "alone at the same B.", "",
           table(["quant", "method", "seeds", "accuracy", "Mtok", "Δ acc pp vs force", "Δ tokens % vs force"], combo_rows), "",
           "## 3. Diagnostics", "",
           "*fired*: % of problems where stopping fires before the run ended. *position*: where in the thinking (% of "
           "its characters). *agree*: stopped answer equals the full run's final answer. *acc stopped vs full*: "
           "accuracy on the fired problems with stopping vs with the full 32k output. *tokens saved*: % of the 32k "
           "run's total tokens.", "",
           table(["quant", "method", "fired %", "position %", "agree %", "acc stopped vs full", "tokens saved %"], diag_rows), ""]
    open(args.out, "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
