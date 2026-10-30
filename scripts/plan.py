"""Expand an eval config (configs/*.yaml) into its list of runs.

Two layouts are accepted:
- pilot: `datasets: [..]`, `max_samples: N`, `seed: S`  -> results/raw/<config>/<dataset>.jsonl
- multi-seed: `datasets: {name: N}`, `seeds: [..]`, `out_dir: D`
  -> D/seed<S>/<config>/<dataset>.jsonl
"""
from dataclasses import dataclass

import yaml


@dataclass(frozen=True)
class Run:
    seed: int
    config: str
    model: str
    dataset: str
    n: int
    out_dir: str            # passed to generate.py --out_dir

    @property
    def path(self):
        return f"{self.out_dir}/{self.config}/{self.dataset}.jsonl"


def load(path):
    cfg = yaml.safe_load(open(path))
    if isinstance(cfg["datasets"], dict):
        datasets, seeds = cfg["datasets"], cfg["seeds"]
        out_dir = lambda s: f"{cfg['out_dir']}/seed{s}"
    else:
        datasets = {d: cfg["max_samples"] for d in cfg["datasets"]}
        seeds = [cfg["seed"]]
        out_dir = lambda s: cfg.get("out_dir", "results/raw")
    # seed outermost, so a complete seed (all configs) is available as early as possible
    runs = [Run(s, name, model, ds, n, out_dir(s))
            for s in seeds for name, model in cfg["configs"].items() for ds, n in datasets.items()]
    return cfg, runs
