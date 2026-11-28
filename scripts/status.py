"""One line per pipeline output: done / partial (n/N) / todo. Run any time; run_pipeline.sh prints it too."""
import argparse
import os

import plan

CALIB_SAMPLES = 256   # scripts/gen_calib.sh --max_samples


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for line in f if line.endswith(b"\n"))


def state(out, total, partial_count=None):
    if os.path.exists(out):
        return "done", f"{total}/{total}"
    partial = out + ".partial"
    if partial_count is None and os.path.exists(partial):
        partial_count = count_lines(partial)
    if partial_count:
        return "partial", f"{partial_count}/{total}"
    return "todo", ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/pilot.yaml")
    args = p.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfg, runs = plan.load(args.config)
    model_name = os.path.basename(os.path.normpath(cfg["model"]))

    rows = [("calibration", *state(f"datasets/gen_data/{model_name}/NuminaMath-1.5.jsonl", CALIB_SAMPLES))]
    for name, entry in cfg["configs"].items():
        path = plan.model_path(entry)
        if path.startswith("outputs/"):
            done = os.path.exists(path if path.endswith(".gguf") else os.path.join(path, "config.json"))
            rows.append((f"quant {name}", "done" if done else "todo", ""))
    multi_seed = len({r.seed for r in runs}) > 1
    for r in runs:
        what = f"eval {'s%d ' % r.seed if multi_seed else ''}{r.config}/{r.dataset}"
        rows.append((what, *state(r.path, r.n)))
    summary = cfg.get("summary", "results/pilot.csv")
    rows.append((f"summary {summary}", "done" if os.path.exists(summary) else "todo", ""))

    for what, st, n in rows:
        print(f"  {st.upper():8} {what:32} {n}")


if __name__ == "__main__":
    main()
