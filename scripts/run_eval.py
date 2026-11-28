"""Run every (seed, config, dataset) of an eval config, one vLLM (or llama-server, for .gguf) process each.

Safe to rerun: finished runs are skipped and interrupted ones resume (see generate.py).
With `reuse_from` in the config, finished pilot results for the same seed and
problems are copied in first instead of being regenerated (see reuse()).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import plan


def reuse(run, src_dir):
    """Seed run.path from <src_dir>/<config>/<dataset>.jsonl if that run used the same seed.

    generate.py's settings are otherwise its defaults in both, and problem i is row i of the
    same dataset split, so the pilot's first N records are this run's first N. A complete
    copy becomes the final file; a shorter one becomes <out>.partial, so generate.py only
    produces the remaining indices.
    """
    src = f"{src_dir}/{run.config}/{run.dataset}.jsonl"
    if not os.path.exists(src) or os.path.exists(run.path) or os.path.exists(run.path + ".partial"):
        return
    recs = [json.loads(line) for line in open(src)]
    if any(r["seed"] != run.seed for r in recs):
        return
    recs = [r for r in recs if r["idx"] < run.n]
    assert sorted(r["idx"] for r in recs) == list(range(len(recs))), src
    os.makedirs(os.path.dirname(run.path), exist_ok=True)
    dst = run.path if len(recs) == run.n else run.path + ".partial"
    with open(dst + ".tmp", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(dst + ".tmp", dst)
    print(f"[seed {run.seed} {run.config} / {run.dataset}] reused {len(recs)}/{run.n} from {src}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--only", nargs="*", help="subset of config names")
    args = p.parse_args()
    cfg, runs = plan.load(args.config)
    ts = time.strftime("%Y%m%d-%H%M%S")

    runs = [r for r in runs if not args.only or r.config in args.only]
    if cfg.get("reuse_from"):
        for run in runs:
            reuse(run, cfg["reuse_from"])

    failed = []
    for run in runs:
        tag = f"seed {run.seed} {run.config} / {run.dataset}"
        if os.path.exists(run.path):
            print(f"[{tag}] done", flush=True)
            continue
        log = f"logs/eval_{run.config}_{run.dataset}_s{run.seed}_{ts}.log"
        if run.model.endswith(".gguf"):
            cmd = [sys.executable, "scripts/generate_gguf.py", "--gguf", run.model, "--tokenizer", cfg["model"],
                   "--parallel", str(cfg.get("parallel", 8))]
        else:
            cmd = [sys.executable, "scripts/generate.py", "--model", run.model]
        cmd += ["--config_name", run.config, "--dataset", run.dataset, "--max_samples", str(run.n),
                "--seed", str(run.seed), "--out_dir", run.out_dir, *run.extra]
        print(f"[{tag}] -> {log}", flush=True)
        with open(log, "w") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
        print(f"[{tag}] exit {rc}", flush=True)
        if rc:
            failed.append(tag)
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
