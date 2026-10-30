"""Run every (config, dataset) pair of a pilot config, one vLLM process each.

Safe to rerun: finished pairs are skipped and interrupted ones resume (see generate.py)."""
import argparse
import subprocess
import sys
import time

import yaml


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pilot.yaml")
    p.add_argument("--only", nargs="*", help="subset of config names")
    args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    ts = time.strftime("%Y%m%d-%H%M%S")

    failed = []
    for name, model in cfg["configs"].items():
        if args.only and name not in args.only:
            continue
        for dataset in cfg["datasets"]:
            log = f"logs/eval_{name}_{dataset}_{ts}.log"
            cmd = [sys.executable, "scripts/generate.py", "--model", model, "--config_name", name,
                   "--dataset", dataset, "--max_samples", str(cfg["max_samples"]), "--seed", str(cfg["seed"])]
            print(f"[{name} / {dataset}] -> {log}", flush=True)
            with open(log, "w") as f:
                rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)
            print(f"[{name} / {dataset}] exit {rc}", flush=True)
            if rc:
                failed.append((name, dataset))
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
