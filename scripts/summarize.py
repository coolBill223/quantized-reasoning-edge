"""Aggregate results/raw/<config>/<dataset>.jsonl into a CSV (accuracy, mean output tokens)."""
import argparse
import glob
import json
import os

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", default="results/raw")
    p.add_argument("--out", default="results/pilot.csv")
    args = p.parse_args()

    rows = []
    for path in sorted(glob.glob(os.path.join(args.raw_dir, "*", "*.jsonl"))):
        recs = [json.loads(line) for line in open(path)]
        n = len(recs)
        rows.append({
            "config": os.path.basename(os.path.dirname(path)),
            "dataset": os.path.splitext(os.path.basename(path))[0],
            "n": n,
            "accuracy": round(100 * sum(r["correct"] for r in recs) / n, 1),
            "avg_output_tokens": round(sum(r["output_tokens"] for r in recs) / n, 1),
            "truncated": sum(r["finish_reason"] == "length" for r in recs),
        })
    df = pd.DataFrame(rows)
    order = ["bf16", "awq-w4g128", "gptq-w4g128", "awq-w3g128", "gptq-w3g128"]
    df["_o"] = df["config"].map({c: i for i, c in enumerate(order)}).fillna(len(order))
    df = df.sort_values(["dataset", "_o", "config"]).drop(columns="_o")
    df.to_csv(args.out, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
