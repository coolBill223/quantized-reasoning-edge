"""Generate reasoning traces with llama.cpp (llama-server, GGUF) and grade them like generate.py.

Same prompt (HF chat template, token ids sent as-is, so no extra BOS), sampling
(T=0.6, top_p=0.95, per-request seed, temperature applied before top-p as in vLLM, all other
llama.cpp samplers off), max_new_tokens = 32768 - prompt length, grading and record format as
generate.py, so analyze.py reads the output unchanged. finish_reason: llama.cpp stop_type
"limit" -> "length", anything else -> "stop".

--budget B (budget forcing): when the output reaches B tokens it is not cut; instead
FORCE (or, if </think> was already emitted, FORCE_AFTER_THINK) is appended and the model
continues for at most --answer_tokens tokens. The continuation is kept only up to the brace that
closes the forced \\boxed{ (the model tends to go on with an explanation and more \\boxed{}s), as
if generation stopped there. finish_reason "forced"; output_tokens counts the B tokens, the forced
string and the kept continuation (answer_tokens; answer_tokens_generated = before the cut). With --prefix_from <dir of a finished run>
the first B tokens are taken from that run (same seed and problems) instead of being generated
again: outputs that finished within B are kept as they are, so the result is paired one to one
with an offline truncation of that run (budget.py).

--penalty L subtracts L from the logits of the overthinking markers (--markers, see markers.py)
at every step via llama.cpp logit_bias, which is applied before temperature and top-p, as in
the logit penalty of arXiv:2606.00206.

Starts its own llama-server with --parallel slots of --max_model_length context each (no
unified KV cache, no context shift, f16 KV cache), then keeps --parallel requests in flight.
Resumable exactly like generate.py: finished problems are appended to <out>.partial and skipped
on rerun; the final file is written only when every problem is done.
"""
import argparse
import json
import os
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from generate import DATASETS, PROMPT_SUFFIX, gold_text, grade, load_partial
from markers import marker_ids

FORCE = "\n</think>\n\nThe final answer is \\boxed{"
FORCE_AFTER_THINK = "\n\nThe final answer is \\boxed{"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SERVER = os.path.join(ROOT, "third_party", "llama.cpp", "build", "bin", "llama-server")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", required=True)
    p.add_argument("--tokenizer", required=True, help="HF model dir (chat template, tokenizer)")
    p.add_argument("--config_name", required=True)
    p.add_argument("--out_dir", default="results/gguf/seed42")
    p.add_argument("--dataset", required=True, choices=["GSM8K", "MATH-500"])
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_model_length", type=int, default=32768)
    p.add_argument("--parallel", type=int, default=8, help="server slots = requests in flight")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--penalty", type=float, default=0.0, help="logit penalty on the overthinking markers")
    p.add_argument("--markers", default="paper", choices=["paper", "paper+nospace"])
    p.add_argument("--budget", type=int, default=0, help="budget forcing at B output tokens (0: off)")
    p.add_argument("--answer_tokens", type=int, default=64, help="max tokens after the forced string")
    p.add_argument("--prefix_from", default=None, help="finished run dir to take the first B tokens from")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def closes_brace(text):
    """True if text closes the brace opened by the forced \\boxed{."""
    depth = 1
    for ch in text:
        depth += {"{": 1, "}": -1}.get(ch, 0)
        if depth == 0:
            return True
    return False


def post(port, path, body, timeout):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start_server(args, log_path):
    cmd = [SERVER, "-m", args.gguf, "--port", str(args.port), "--host", "127.0.0.1",
           "-ngl", "999", "-fa", "on",
           "-c", str(args.max_model_length * args.parallel), "-np", str(args.parallel),
           "--no-kv-unified", "--no-context-shift", "--cache-type-k", "f16", "--cache-type-v", "f16",
           "--no-webui", "--metrics"]
    log = open(log_path, "a")
    print(" ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with {proc.returncode}, see {log_path}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except OSError:
            pass
        time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"llama-server not healthy after 600 s, see {log_path}")


def main():
    args = parse_args()
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out_path = f"{args.out_dir}/{args.config_name}/{args.dataset}.jsonl"
    partial_path = out_path + ".partial"
    if args.overwrite:
        for p in (out_path, partial_path):
            if os.path.exists(p):
                os.remove(p)
    if os.path.exists(out_path):
        print(f"{out_path} exists, skipping (use --overwrite)")
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    path, kwargs, qfield = DATASETS[args.dataset]
    ds = load_dataset(path, **kwargs)
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    # generate.py hands vLLM the rendered template as text; it tokenizes to exactly these ids
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": row[qfield] + PROMPT_SUFFIX}],
                                             tokenize=False, add_generation_prompt=True) for row in ds]
    prompt_ids = [tokenizer(p, add_special_tokens=False).input_ids for p in prompts]

    logit_bias = []
    if args.penalty:
        ids, skipped = marker_ids(tokenizer, args.markers)
        logit_bias = [[i, -args.penalty] for i in sorted(ids)]
        print(f"penalty {args.penalty} on {len(ids)} {args.markers} markers (skipped, not one token: {skipped}): "
              f"{sorted(ids.values())}", flush=True)

    prefix = {}
    if args.budget and args.prefix_from:
        # tokenize in the main thread (the tokenizer is shared); re-tokenized text = generated ids up to rare merges
        base = {r["idx"]: r for r in map(json.loads, open(f"{args.prefix_from}/{args.dataset}.jsonl"))}
        assert all(base[i]["seed"] == args.seed for i in range(len(ds))), args.prefix_from
        for i in range(len(ds)):
            if base[i]["output_tokens"] <= args.budget:
                prefix[i] = base[i]
            else:
                ids = tokenizer(base[i]["output"], add_special_tokens=False).input_ids[:args.budget]
                prefix[i] = (ids, tokenizer.decode(ids))
    force_ids = {f: tokenizer(f, add_special_tokens=False).input_ids for f in (FORCE, FORCE_AFTER_THINK)}

    done = load_partial(partial_path)
    todo = [i for i in range(len(ds)) if i not in done]
    print(f"{len(done)}/{len(ds)} already done, {len(todo)} to generate", flush=True)

    if todo:
        server = start_server(args, f"{os.path.splitext(out_path)[0]}.server.log")
        lock = threading.Lock()
        t0 = time.time()

        def complete(prompt, n_predict):
            body = {"prompt": prompt, "n_predict": n_predict,
                    "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                    "samplers": ["temperature", "top_p"], "top_k": 0, "min_p": 0.0, "typical_p": 1.0,
                    "repeat_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
                    "dry_multiplier": 0.0, "xtc_probability": 0.0, "top_n_sigma": -1.0,
                    "logit_bias": logit_bias, "cache_prompt": False, "stream": False, "return_tokens": True}
            return post(args.port, "/completion", body, timeout=6 * 3600)

        def run(idx):
            """-> idx, (output text, output tokens, finish_reason, extra record fields)"""
            limit = args.max_model_length - len(prompt_ids[idx])
            if not args.budget:
                out = complete(prompt_ids[idx], limit)
                return idx, (out["content"], out["tokens_predicted"],
                             "length" if out.get("stop_type") == "limit" else "stop", {})
            extra = {"budget": args.budget, "forced": False}
            if args.prefix_from:
                if isinstance(prefix[idx], dict):
                    r = prefix[idx]
                    return idx, (r["output"], r["output_tokens"], r["finish_reason"], extra)
                ids, text = prefix[idx]
            else:
                out = complete(prompt_ids[idx], min(args.budget, limit))
                if out.get("stop_type") != "limit":
                    return idx, (out["content"], out["tokens_predicted"], "stop", extra)
                ids, text = out["tokens"], out["content"]
            force = FORCE_AFTER_THINK if "</think>" in text else FORCE
            out = complete(prompt_ids[idx] + ids + force_ids[force], args.answer_tokens)
            extra.update(forced=True, cont_ids=out["tokens"], cont_text=out["content"])
            return idx, (text + force, len(ids) + len(force_ids[force]), "forced", extra)

        try:
            with open(partial_path, "a") as f, ThreadPoolExecutor(args.parallel) as pool:
                for fut in as_completed([pool.submit(run, i) for i in todo]):
                    idx, (text, n_tokens, finish, extra) = fut.result()
                    if extra.get("forced"):
                        # keep the continuation up to the brace closing the forced \boxed{ (main thread: tokenizer)
                        cont, text_cont = extra.pop("cont_ids"), extra.pop("cont_text")
                        k = next((k for k in range(1, len(cont) + 1)
                                  if closes_brace(tokenizer.decode(cont[:k]))), None)
                        if k is not None:
                            text_cont = tokenizer.decode(cont[:k])
                        extra.update(closed=k is not None, answer_tokens=k or len(cont),
                                     answer_tokens_generated=len(cont))
                        text, n_tokens = text + text_cont, n_tokens + (k or len(cont))
                    row = ds[idx]
                    correct, extracted, gold_extracted = grade(args.dataset, gold_text(args.dataset, row), text)
                    rec = {
                        "idx": idx,
                        "id": row.get("unique_id", f"{args.dataset}/test/{idx}"),
                        "config": args.config_name,
                        "dataset": args.dataset,
                        "seed": args.seed,
                        "question": row[qfield],
                        "output": text,
                        "output_tokens": n_tokens,
                        "finish_reason": finish,
                        "extracted_answer": extracted,
                        "gold": gold_extracted,
                        "correct": correct,
                        **extra,
                    }
                    with lock:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                        done[idx] = rec
                    print(f"[{len(done)}/{len(ds)}] idx={idx} tokens={rec['output_tokens']} "
                          f"{rec['finish_reason']} t={time.time() - t0:.0f}s", flush=True)
        finally:
            server.terminate()
            server.wait(timeout=60)
        print(f"generated {len(todo)} responses in {time.time() - t0:.0f}s")

    recs = [done[i] for i in range(len(ds))]
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)
    os.remove(partial_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
