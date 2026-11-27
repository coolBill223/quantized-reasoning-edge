"""Generate reasoning traces with vLLM and grade them.

Mirrors upstream inference.py + lighteval_custom/tasks/reasoning.py:
same prompt suffix, chat template, sampling (T=0.6, top_p=0.95, per-request seed),
max_model_length=32768 with max_new_tokens capped to the remaining context,
and the same math-verify extraction configs / precision for grading.

Eval mode writes one JSON line per problem to
  <out_dir>/<config>/<dataset>.jsonl   (out_dir default: results/raw)
Calibration mode (--dataset NuminaMath-1.5) writes the upstream format
  datasets/gen_data/<model_name>/NuminaMath-1.5.jsonl
that methods/utils/data_utils.get_reasoning_data() reads.

--budget B --prefix_from <finished run dir> (budget forcing, as generate_gguf.py --budget --prefix_from): problems
that finished within B tokens in that run are copied (and regraded); for the others the first B tokens of its output
(re-tokenized) are followed by FORCE (FORCE_AFTER_THINK if </think> is already in them) and the model writes at most
--answer_tokens more tokens with the same sampling and seed, kept up to the brace that closes the forced \\boxed{.
Record fields and finish_reason "forced" as generate_gguf.py, so forcing_report.py / analyze.py read them unchanged.

Resumable: each finished problem is appended (and fsync'ed) to <out>.partial as soon as
vLLM completes it; a rerun skips the indices already there. The final file is written
(in dataset order) only once every problem is done, so its existence means "complete".
"""
import argparse
import json
import os
import time

import _upstream

PROMPT_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."

# hf dir, load_dataset kwargs, question field
DATASETS = {
    "GSM8K": ("datasets/gsm8k", {"name": "main", "split": "test"}, "question"),
    "MATH-500": ("datasets/MATH-500", {"split": "test"}, "problem"),
    "NuminaMath-1.5": ("datasets/NuminaMath-1.5", {"split": "train"}, "problem"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--config_name", default=None, help="<out_dir>/<config_name>/ (default: model dir name)")
    p.add_argument("--out_dir", default="results/raw")
    p.add_argument("--dataset", required=True, choices=list(DATASETS))
    p.add_argument("--max_samples", type=int, default=None, help="first N problems, as lighteval max_samples")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_model_length", type=int, default=32768)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    p.add_argument("--budget", type=int, default=0, help="budget forcing at B output tokens (needs --prefix_from)")
    p.add_argument("--answer_tokens", type=int, default=64, help="max tokens after the forced string")
    p.add_argument("--prefix_from", default=None, help="finished run dir to take the first B tokens from")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def gold_text(dataset, row):
    if dataset == "GSM8K":
        # upstream passes the whole rationale; the canonical answer is after '####'
        return row["answer"].split("####")[-1].strip().replace(",", "")
    if dataset == "MATH-500":
        return row["solution"]   # upstream gold: \boxed{} in the solution, LaTeX extraction
    return row["answer"]


def grade(dataset, gold, prediction):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    # pred extraction identical for all math tasks upstream: Expr, then LaTeX with boxed first
    pred_cfg = (ExprExtractionConfig(), LatexExtractionConfig(boxed_match_priority=0))
    gold_cfg = (LatexExtractionConfig(),) if dataset == "MATH-500" else (ExprExtractionConfig(),)
    gold_parsed = parse(gold, extraction_config=gold_cfg, fallback_mode="first_match")
    pred_parsed = parse(prediction, extraction_config=pred_cfg, fallback_mode="first_match")
    correct = bool(gold_parsed) and bool(pred_parsed) and verify(gold_parsed, pred_parsed, float_rounding=5)
    extracted = str(pred_parsed[-1]) if pred_parsed else None
    gold_extracted = str(gold_parsed[-1]) if gold_parsed else None
    return correct, extracted, gold_extracted


def load_partial(path):
    """idx -> record from an append-only .partial file; cuts off a torn last line left by a crash."""
    done, good = {}, 0
    if not os.path.exists(path):
        return done
    with open(path, "rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                break
            done[rec["idx"]] = rec
            good += len(line)
    if good != os.path.getsize(path):
        print(f"{path}: dropping torn tail ({os.path.getsize(path) - good} bytes)")
        with open(path, "r+b") as f:
            f.truncate(good)
    return done


def main():
    args = parse_args()
    _upstream.setup()

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    model_name = os.path.basename(os.path.normpath(args.model))
    calib = args.dataset == "NuminaMath-1.5"
    if calib:
        out_path = f"datasets/gen_data/{model_name}/{args.dataset}.jsonl"
    else:
        out_path = f"{args.out_dir}/{args.config_name or model_name}/{args.dataset}.jsonl"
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

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": row[qfield] + PROMPT_SUFFIX}],
                                             tokenize=False, add_generation_prompt=True) for row in ds]
    prompt_lens = [len(tokenizer(p, add_special_tokens=False).input_ids) for p in prompts]
    params = [SamplingParams(temperature=args.temperature, top_p=args.top_p, seed=args.seed,
                             max_tokens=args.max_model_length - n) for n in prompt_lens]
    forced = {}   # idx -> (prefix ids, prefix text, force string): the problems that need a forced continuation
    if args.budget:
        from vllm.inputs import TokensPrompt
        from generate_gguf import FORCE, FORCE_AFTER_THINK, closes_brace
        assert args.prefix_from and not calib, "--budget needs --prefix_from (eval datasets only)"
        base = {r["idx"]: r for r in map(json.loads, open(f"{args.prefix_from}/{args.dataset}.jsonl"))}
        assert all(base[i]["seed"] == args.seed for i in range(len(ds))), args.prefix_from
        force_ids = {f: tokenizer(f, add_special_tokens=False).input_ids for f in (FORCE, FORCE_AFTER_THINK)}
        for i in range(len(ds)):
            if base[i]["output_tokens"] > args.budget:
                ids = tokenizer(base[i]["output"], add_special_tokens=False).input_ids[:args.budget]
                text = tokenizer.decode(ids)
                forced[i] = (ids, text, FORCE_AFTER_THINK if "</think>" in text else FORCE)
        # the rendered template tokenizes to the ids vLLM uses for a text prompt (see generate_gguf.py)
        prompts = {i: TokensPrompt(prompt_token_ids=tokenizer(prompts[i], add_special_tokens=False).input_ids
                                   + ids + force_ids[f]) for i, (ids, _, f) in forced.items()} | \
                  {i: prompts[i] for i in range(len(ds)) if i not in forced}
        params = [SamplingParams(temperature=args.temperature, top_p=args.top_p, seed=args.seed,
                                 max_tokens=args.answer_tokens) for _ in range(len(ds))]

    def record(idx, gen):
        if calib:
            return {"idx": idx, "full_prompt": prompts[idx], "generated_text": [gen.text],
                    "output_tokens": len(gen.token_ids), "finish_reason": gen.finish_reason}
        row = ds[idx]
        gold = gold_text(args.dataset, row)
        extra = {}
        if args.budget:
            if idx in forced:
                ids, text, f = forced[idx]
                cont = list(gen.token_ids)
                k = next((k for k in range(1, len(cont) + 1) if closes_brace(tokenizer.decode(cont[:k]))), None)
                text_cont = tokenizer.decode(cont[:k]) if k is not None else gen.text
                out_text, n_tokens, finish = text + f + text_cont, len(ids) + len(force_ids[f]) + (k or len(cont)), "forced"
                extra = {"budget": args.budget, "forced": True, "closed": k is not None,
                         "answer_tokens": k or len(cont), "answer_tokens_generated": len(cont)}
            else:
                b = base[idx]
                out_text, n_tokens, finish = b["output"], b["output_tokens"], b["finish_reason"]
                extra = {"budget": args.budget, "forced": False}
        else:
            out_text, n_tokens, finish = gen.text, len(gen.token_ids), gen.finish_reason
        correct, extracted, gold_extracted = grade(args.dataset, gold, out_text)
        return {
            "idx": idx,
            "id": row.get("unique_id", f"{args.dataset}/test/{idx}"),
            "config": args.config_name or model_name,
            "dataset": args.dataset,
            "seed": args.seed,
            "question": row[qfield],
            "output": out_text,
            "output_tokens": n_tokens,
            "finish_reason": finish,
            "extracted_answer": extracted,
            "gold": gold_extracted,
            "correct": correct,
            **extra,
        }

    done = load_partial(partial_path)
    if args.budget:   # unforced problems need no GPU: the base run's record, regraded
        with open(partial_path, "a") as f:
            for i in range(len(ds)):
                if i not in forced and i not in done:
                    done[i] = record(i, None)
                    f.write(json.dumps(done[i], ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
    todo = [i for i in range(len(ds)) if i not in done]
    print(f"{len(done)}/{len(ds)} already done, {len(todo)} to generate", flush=True)

    if todo:
        llm = LLM(args.model, dtype=args.dtype, max_model_len=args.max_model_length,
                  gpu_memory_utilization=args.gpu_memory_utilization, seed=args.seed,
                  enable_prefix_caching=False)
        # Same request path as LLM.generate() (vLLM 0.32), but we drive the engine loop
        # ourselves so each request is persisted the moment it finishes.
        # Outputs carry the external id str(next(llm.request_counter)), assigned in submission order.
        first = llm.request_counter.counter
        llm._add_completion_requests(prompts=[prompts[i] for i in todo],
                                     params=[params[i] for i in todo], use_tqdm=False)
        req2idx = {str(first + k): i for k, i in enumerate(todo)}
        t0 = time.time()
        with open(partial_path, "a") as f:
            while llm.llm_engine.has_unfinished_requests():
                for out in llm.llm_engine.step():
                    if not out.finished:
                        continue
                    idx = req2idx[out.request_id]
                    rec = record(idx, out.outputs[0])
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                    done[idx] = rec
                    print(f"[{len(done)}/{len(ds)}] idx={idx} tokens={rec['output_tokens']} "
                          f"{rec['finish_reason']} t={time.time() - t0:.0f}s", flush=True)
        print(f"generated {len(todo)} responses in {time.time() - t0:.0f}s")

    recs = [done[i] for i in range(len(ds))]
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w") as f:
        if calib:
            # upstream format: a JSON list (despite the .jsonl name) of {full_prompt, generated_text: [str]}
            json.dump([{"full_prompt": r["full_prompt"], "generated_text": r["generated_text"]} for r in recs],
                      f, indent=1)
        else:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp_path, out_path)
    os.remove(partial_path)
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
