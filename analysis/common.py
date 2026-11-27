"""Loading the Jetson runs (read-only)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JR = os.path.join(ROOT, "jetson", "results")
P15, P7 = "DeepSeek-R1-Distill-Qwen-1.5B-", "DeepSeek-R1-Distill-Qwen-7B-"


def load(cfg):
    return {r["idx"]: r for r in map(json.loads, open(os.path.join(JR, cfg, "MATH-500.jsonl")))}


def short(cfg):
    return cfg.replace(P15, "1.5B ").replace(P7, "7B ")
