"""Expand an eval config (configs/*.yaml) into its list of runs.

Two layouts are accepted:
- pilot: `datasets: [..]`, `max_samples: N`, `seed: S`  -> results/raw/<config>/<dataset>.jsonl
- multi-seed: `datasets: {name: N}`, `seeds: [..]`, `out_dir: D`
  -> D/seed<S>/<config>/<dataset>.jsonl

A config entry is a model path, or a mapping {model: path, <flag>: value, ...} whose other keys
are passed to the generator as --<flag> value (e.g. the logit penalty of generate_gguf.py).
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
    extra: tuple = ()       # extra generator flags from a mapping config entry

    @property
    def path(self):
        return f"{self.out_dir}/{self.config}/{self.dataset}.jsonl"


def model_path(entry):
    return entry["model"] if isinstance(entry, dict) else entry


def extra_args(entry):
    if not isinstance(entry, dict):
        return ()
    return tuple(a for k, v in entry.items() if k != "model" for a in (f"--{k}", str(v)))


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
    runs = [Run(s, name, model_path(entry), ds, n, out_dir(s), extra_args(entry))
            for s in seeds for name, entry in cfg["configs"].items() for ds, n in datasets.items()]
    return cfg, runs
