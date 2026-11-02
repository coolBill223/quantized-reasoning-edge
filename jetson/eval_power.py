"""MATH-500 on llama-server with per-problem energy from tegrastats (standard library only).

Same prompts (token ids from data/math500.jsonl), sampling (T=0.6, top_p=0.95, per-request seed, temperature
then top-p, other samplers off) and server settings as the workstation runs, so records match
scripts/generate_gguf.py; grade.py adds correct / extracted_answer afterwards.

Energy: tegrastats runs for the whole job. Each problem's energy is the integral of power over its own
[t_start, t_end]; with --parallel > 1 every power slice is split evenly among the problems running then.
energy_J = gross, energy_net_J = minus the idle power from --idle (measure_idle.py), per rail and "total".

--budget B (budget forcing): generate at most B tokens; if that limit is hit, append
"\\n</think>\\n\\nThe final answer is \\boxed{" (without </think> if it was already emitted) and continue,
streamed, until the brace of that \\boxed{ closes (the connection is then closed, which stops generation) or
--answer_tokens tokens. Time and energy include the forced part.

Resumable: finished problems are appended to <out>.partial and skipped on rerun.
  python3 eval_power.py --gguf models/X.gguf --config_name 1.5b-q4_k_m --idle idle/X.json --max_samples 100
"""
import argparse
import json
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from common import HERE, add_server_args, device_info, post, start_server, stop_server
from power import Tegrastats, energy

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "samplers": ["temperature", "top_p"], "top_k": 0, "min_p": 0.0,
            "typical_p": 1.0, "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
            "dry_multiplier": 0.0, "xtc_probability": 0.0, "top_n_sigma": -1.0, "cache_prompt": False}


def closes_brace(text):
    """True if text closes the brace opened by the forced \\boxed{."""
    depth = 1
    for ch in text:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth == 0:
            return True
    return False


def stream_until_closed(port, body, timeout=600):
    """Stream a completion, stop reading (and so generation) once the forced \\boxed{ closes.
    -> (text, n_tokens, closed)"""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=json.dumps({**body, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    text, n = "", 0
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            chunk = json.loads(line[6:])
            piece = chunk.get("content", "")
            if piece or chunk.get("tokens"):
                n += max(1, len(chunk.get("tokens") or []))
                text += piece
                if closes_brace(text):
                    return text, n, True
            if chunk.get("stop"):
                break
    return text, n, False


def load_partial(path):
    done = {}
    if os.path.exists(path):
        for line in open(path, "rb"):
            if not line.endswith(b"\n"):
                break                                   # torn last line from a crash
            r = json.loads(line)
            done[r["idx"]] = r
    return done


def main():
    p = argparse.ArgumentParser()
    add_server_args(p)
    p.add_argument("--config_name", required=True)
    p.add_argument("--out_dir", default="results")
    p.add_argument("--data", default=os.path.join(HERE, "data"))
    p.add_argument("--max_samples", type=int, default=None, help="first N problems (default all 500)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--idle", default=None, help="measure_idle.py json, subtracted for energy_net_J")
    p.add_argument("--budget", type=int, default=0, help="budget forcing at B output tokens (0: off)")
    p.add_argument("--answer_tokens", type=int, default=64)
    args = p.parse_args()

    meta = json.load(open(os.path.join(args.data, "meta.json")))
    probs = [json.loads(line) for line in open(os.path.join(args.data, "math500.jsonl"))][:args.max_samples]
    idle = json.load(open(args.idle))["idle_mW"] if args.idle else None
    run_dir = os.path.join(args.out_dir, args.config_name)
    out_path = os.path.join(run_dir, "MATH-500.jsonl")
    partial_path = out_path + ".partial"
    if os.path.exists(out_path):
        print(f"{out_path} exists, skipping")
        return
    os.makedirs(run_dir, exist_ok=True)
    done = load_partial(partial_path)
    todo = [q for q in probs if q["idx"] not in done]
    print(f"{len(done)}/{len(probs)} already done, {len(todo)} to generate", flush=True)

    if todo:
        server = start_server(args, os.path.join(run_dir, "server.log"))
        ts = Tegrastats(args.interval_ms, args.tegrastats, os.path.join(run_dir, "tegrastats.log")).start()
        spans, lock = {}, threading.Lock()                # idx -> [t_start, t_end or None]
        running = lambda t: sum(s <= t and (e is None or t <= e) for s, e in spans.values())
        t_job = time.time()

        def run(q):
            idx, ids = q["idx"], q["prompt_ids"]
            limit = args.max_model_length - len(ids)
            n_predict = min(args.budget, limit) if args.budget else limit
            body = {"prompt": ids, "n_predict": n_predict, "seed": args.seed, "return_tokens": True,
                    "stream": False, **SAMPLING}
            with lock:
                spans[idx] = [time.time(), None]
            out = post(args.port, "/completion", body)
            text, n_tokens = out["content"], out["tokens_predicted"]
            hit = out.get("stop_type") == "limit"
            rec = {"finish_reason": "length" if hit else "stop", "timings": out.get("timings")}
            if args.budget:
                rec.update(budget=args.budget, forced=False)
                if hit:
                    key = "force_after_think" if "</think>" in text else "force"
                    cont, k, closed = stream_until_closed(args.port, {
                        **body, "prompt": ids + out["tokens"] + meta[key + "_ids"], "n_predict": args.answer_tokens})
                    text += meta[key] + cont
                    n_tokens += len(meta[key + "_ids"]) + k
                    rec.update(finish_reason="forced", forced=True, closed=closed, answer_tokens=k)
            t_end = time.time()
            with lock:
                spans[idx][1] = t_end
            return q, text, n_tokens, rec

        try:
            with open(partial_path, "a") as f, ThreadPoolExecutor(args.parallel) as pool:
                for fut in as_completed([pool.submit(run, q) for q in todo]):
                    q, text, n_tokens, rec = fut.result()
                    t0, t1 = spans[q["idx"]]
                    time.sleep(2 * args.interval_ms / 1000)        # let the samples after t_end arrive
                    with lock:
                        frozen = {i: list(s) for i, s in spans.items()}
                    share = lambda t: sum(s <= t and (e is None or t <= e) for s, e in frozen.values())
                    samples = ts.snapshot(t0 - 1, t1 + 1)
                    e = energy(samples, t0, t1, share=share)
                    record = {"idx": q["idx"], "id": q["id"], "config": args.config_name, "dataset": "MATH-500",
                              "seed": args.seed, "question": q["question"], "gold_text": q["gold"],
                              "output": text, "output_tokens": n_tokens, "prompt_tokens": len(q["prompt_ids"]),
                              **rec, "t_start": round(t0, 3), "t_end": round(t1, 3), "latency_s": round(t1 - t0, 3),
                              "energy_J": {r: round(v, 2) for r, v in e.items()},
                              "energy_net_J": ({r: round(v, 2) for r, v in energy(samples, t0, t1, idle, share).items()}
                                               if idle else None),
                              "parallel": args.parallel}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    done[q["idx"]] = record
                    print(f"[{len(done)}/{len(probs)}] idx={q['idx']} tokens={n_tokens} {record['finish_reason']} "
                          f"{t1 - t0:.1f}s {e.get('total', 0):.0f}J running={running(time.time())}", flush=True)
        finally:
            ts.stop()
            stop_server(server)
        job = {"config": args.config_name, "gguf": args.gguf, "parallel": args.parallel, "budget": args.budget,
               "seed": args.seed, "n": len(todo), "wall_s": round(time.time() - t_job, 1), "idle": args.idle,
               "interval_ms": args.interval_ms, "device": device_info()}
        with open(os.path.join(run_dir, "jobs.jsonl"), "a") as f:   # one line per (resumed) job
            f.write(json.dumps(job) + "\n")

    with open(out_path + ".tmp", "w") as f:
        for q in probs:
            f.write(json.dumps(done[q["idx"]], ensure_ascii=False) + "\n")
    os.replace(out_path + ".tmp", out_path)
    os.remove(partial_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
