"""Idle power, measured once per model and power mode, subtracted by eval_power.py (--idle).

Default: llama-server running with the model loaded but no request (the baseline a deployment pays anyway);
--no_server measures the bare system. Waits --settle seconds, then samples for --seconds and writes
{rail: mean mW} with the device info to --out (default idle/<gguf name>.json).
  python3 measure_idle.py --gguf models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf
"""
import argparse
import json
import os
import statistics
import time

from common import add_server_args, device_info, start_server, stop_server
from power import Tegrastats, mean_power


def main():
    p = argparse.ArgumentParser()
    add_server_args(p)
    p.add_argument("--seconds", type=float, default=120)
    p.add_argument("--settle", type=float, default=30, help="wait after loading before sampling")
    p.add_argument("--no_server", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    name = os.path.splitext(os.path.basename(args.gguf))[0]
    out = args.out or os.path.join("idle", ("system" if args.no_server else name) + ".json")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    server = None if args.no_server else start_server(args, os.path.splitext(out)[0] + ".server.log")
    try:
        ts = Tegrastats(args.interval_ms, args.tegrastats, os.path.splitext(out)[0] + ".tegrastats.log").start()
        print(f"settling {args.settle:.0f} s, then sampling {args.seconds:.0f} s", flush=True)
        time.sleep(args.settle)
        t0 = time.time()
        time.sleep(args.seconds)
        samples = ts.snapshot(t0, time.time())
        ts.stop()
    finally:
        if server:
            stop_server(server)
    mw = mean_power(samples)
    totals = [s["total"] for _, s in samples]
    res = {"gguf": None if args.no_server else args.gguf, "with_server": not args.no_server,
           "seconds": samples[-1][0] - samples[0][0], "n_samples": len(samples),
           "idle_mW": {r: round(v, 1) for r, v in mw.items()},
           "total_mW_std": round(statistics.pstdev(totals), 1), "device": device_info()}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res["idle_mW"]), f"(total std {res['total_mW_std']} mW) -> {out}")


if __name__ == "__main__":
    main()
