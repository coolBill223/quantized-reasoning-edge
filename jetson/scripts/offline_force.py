"""Offline budget forcing on the Jetson: time and energy of a --budget B run estimated from the 32k run.

For every problem of the 32k run (same prompts, seed, sampling and server as eval_power.py --budget B):
  - finished within B tokens: the forced run would be the same generation -> the 32k record as it is;
  - longer: the first B tokens are the 32k run's. Time to token B = prompt_ms + decode time from
    ms/token(pos) = a + b*pos (least squares of the run's mean ms/token on n/2); energy = the 32k run's
    tegrastats integral over [t_start, t_start + t_gen]. Forced part (second request, cache_prompt off:
    re-prefill of prompt + B + force ids at the run's mean prefill speed, then k answer tokens) at the mean
    power of that window.
k and the forced answer: --answers (scripts/generate_gguf.py --budget B --prefix_from <32k run>, i.e. the first
B tokens of the Jetson run continued on the workstation), else --online (validation only), else --default_k.

--online DIR: per-problem comparison with an online eval_power.py --budget B run: identical first B tokens
(text before the forced string is a prefix of the 32k output), energy and latency error.
--out FILE: the estimated run in eval_power.py's record format (offline: true), for grade.py.

  python3 offline_force.py --full results/X-32k --idle idle/X.json --budget 8192 --online results/X-force8k
  python3 offline_force.py --full results_smoke/smoke-q4km-32k --idle idle_smoke/X.json --budget 1024 \
      --online results_smoke/smoke-q4km-force1k            # the smoke check (+0.7 % mean, max 2.0 %)
"""
import argparse
import json
import os
import sys

J = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, J)
from power import energy, parse  # noqa: E402


def load(path):
    if os.path.isdir(path):
        path = os.path.join(path, "MATH-500.jsonl")
    return {r["idx"]: r for r in map(json.loads, open(path))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", required=True, help="32k run dir (MATH-500.jsonl, tegrastats.log)")
    p.add_argument("--idle", required=True, help="measure_idle.py json of the same model and power mode")
    p.add_argument("--budget", type=int, required=True)
    p.add_argument("--meta", default=os.path.join(J, "data", "meta.json"))
    p.add_argument("--answers", help="generate_gguf.py --budget B --prefix_from <full> output jsonl")
    p.add_argument("--online", help="online eval_power.py --budget B run dir, for the comparison")
    p.add_argument("--default_k", type=int, default=4, help="answer tokens if neither --answers nor --online")
    p.add_argument("--tokenizer", help="HF tokenizer dir: count the tokens of the online prefix")
    p.add_argument("--tol", type=float, default=2.0, help="per-problem energy tolerance, %%")
    p.add_argument("--out", help="write the offline run (eval_power.py record format)")
    p.add_argument("--report", help="write the comparison as JSON")
    args = p.parse_args()
    B = args.budget

    full = load(args.full)
    idle = json.load(open(args.idle))["idle_mW"]
    meta = json.load(open(args.meta))
    answers = load(args.answers) if args.answers else {}
    onl = load(args.online) if args.online else {}
    tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(args.tokenizer)

    samples = []
    for line in open(os.path.join(args.full, "tegrastats.log")):
        t, _, rest = line.partition(" ")
        pw = parse(rest)
        if pw:
            samples.append((float(t), pw))

    rs = list(full.values())
    xs = [r["timings"]["predicted_n"] / 2 for r in rs]
    ys = [r["timings"]["predicted_per_token_ms"] for r in rs]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    pp = sum(r["timings"]["prompt_per_second"] for r in rs) / len(rs)
    print(f"decode ms/token(pos) = {a:.2f} + {b * 1000:.3f}e-3*pos ; prefill ~{pp:.0f} tok/s ; {len(rs)} problems")

    out_recs, rows = [], []
    for i in sorted(full):
        r = full[i]
        if r["output_tokens"] <= B:             # not forced: same generation as the 32k run
            rec = {**r, "budget": B, "forced": False}
            t_off = r["latency_s"]
            e_net, e_gross = r["energy_net_J"], r["energy_J"]
            k = None
        else:
            t0 = r["t_start"]
            t_gen = r["timings"]["prompt_ms"] / 1000 + B * (a + b * B / 2) / 1000
            g_net = energy(samples, t0, t0 + t_gen, idle)
            g_gross = energy(samples, t0, t0 + t_gen)
            if i in answers:
                ans = answers[i]
                k = ans["answer_tokens"]
            elif i in onl and onl[i].get("forced"):
                ans, k = None, onl[i]["answer_tokens"]
            else:
                ans, k = None, args.default_k
            # force string length: force_after_think if </think> was emitted within the first B tokens
            # (approximated by the 32k text up to the online/answers cut when available, else force ids)
            nf = len(meta["force_ids"])
            if ans is not None and ans.get("output", "").rfind(meta["force"]) < 0:
                nf = len(meta["force_after_think_ids"])
            t_force = (r["prompt_tokens"] + B + nf) / pp + k * (a + b * (B + nf)) / 1000
            e_net = {rail: v + v / t_gen * t_force for rail, v in g_net.items()}
            e_gross = {rail: v + v / t_gen * t_force for rail, v in g_gross.items()}
            t_off = t_gen + t_force
            rec = {key: v for key, v in r.items() if key not in ("correct", "extracted_answer", "gold")}
            rec.update(output=ans["output"] if ans else None, output_tokens=B + nf + k, finish_reason="forced",
                       budget=B, forced=True, closed=ans.get("closed") if ans else None, answer_tokens=k,
                       t_end=round(t0 + t_off, 3), latency_s=round(t_off, 3),
                       energy_J={x: round(v, 2) for x, v in e_gross.items()},
                       energy_net_J={x: round(v, 2) for x, v in e_net.items()})
        rec.update(config=f"{r['config'].removesuffix('-32k')}-force{B // 1024}k-offline", offline=True,
                   offline_from=os.path.basename(os.path.normpath(args.full)))
        out_recs.append(rec)

        if i in onl:
            on = onl[i]
            if on.get("forced"):
                out = on["output"]
                cut = out.rfind(meta["force"])
                if cut < 0:
                    cut = out.rfind(meta["force_after_think"])
                prefix = out[:cut]
                same = r["output"].startswith(prefix) and r["output_tokens"] > B
                d = next((j for j, (x, y) in enumerate(zip(prefix, r["output"])) if x != y), None)
                ntok = len(tok(prefix, add_special_tokens=False).input_ids) if tok else None
                t_gen_on = (on["timings"]["prompt_ms"] + on["timings"]["predicted_ms"]) / 1000
            else:
                same = on["output"] == r["output"] and r["output_tokens"] <= B
                d = next((j for j, (x, y) in enumerate(zip(on["output"], r["output"])) if x != y), None)
                prefix, ntok, t_gen_on = on["output"], None, None
            on_net, off_net = on["energy_net_J"]["total"], e_net["total"]
            on_g, off_g = on["energy_J"]["total"], e_gross["total"]
            ans_on = on["output"][len(prefix):] if on.get("forced") else None
            ans_off = rec["output"][len(prefix):] if on.get("forced") and rec.get("output") else None
            rows.append(dict(idx=i, forced_on=bool(on.get("forced")), forced_off=rec["forced"], same=same,
                             first_diff_char=d, prefix_chars=len(prefix), prefix_tokens=ntok,
                             full_tokens=r["output_tokens"], on_net=on_net, off_net=round(off_net, 2),
                             err_net=100 * (off_net / on_net - 1), on_gross=on_g, off_gross=round(off_g, 2),
                             err_gross=100 * (off_g / on_g - 1), lat_on=on["latency_s"], lat_off=round(t_off, 3),
                             gen_on=t_gen_on, force_on=(on["latency_s"] - t_gen_on) if t_gen_on else None,
                             k_on=on.get("answer_tokens"), k_off=k,
                             ans_on=ans_on, ans_off=ans_off))

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            for rec in out_recs:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"saved {args.out} ({sum(x['forced'] for x in out_recs)} forced of {len(out_recs)})")

    if rows:
        print(f"{'idx':>3} {'tok32k':>6} {'F':>1} {'same':>5} {'online J':>9} {'offline J':>9} {'net%':>6} "
              f"{'gross%':>6} {'lat on':>7} {'lat off':>7} {'k on/off':>8}")
        for x in rows:
            print(f"{x['idx']:>3} {x['full_tokens']:>6} {'F' if x['forced_on'] else '-'} {str(x['same']):>5} "
                  f"{x['on_net']:9.1f} {x['off_net']:9.1f} {x['err_net']:+6.2f} {x['err_gross']:+6.2f} "
                  f"{x['lat_on']:7.1f} {x['lat_off']:7.1f} {str(x['k_on']):>4}/{str(x['k_off']):<4}")
        forced = [x for x in rows if x["forced_on"]]
        bad = [x for x in rows if abs(x["err_net"]) > args.tol]
        mean = lambda v: sum(v) / len(v) if v else float("nan")
        summ = dict(n=len(rows), forced_online=len(forced), forced_offline=sum(x["forced_off"] for x in rows),
                    forced_match=sum(x["forced_on"] == x["forced_off"] for x in rows),
                    same_forced=sum(x["same"] for x in forced), same_unforced=sum(x["same"] for x in rows if not x["forced_on"]),
                    within_tol=len(rows) - len(bad), tol=args.tol,
                    max_abs_err_net=max(abs(x["err_net"]) for x in rows),
                    max_abs_err_net_forced=max((abs(x["err_net"]) for x in forced), default=None),
                    mean_err_net=mean([x["err_net"] for x in rows]),
                    total_err_net=100 * (sum(x["off_net"] for x in rows) / sum(x["on_net"] for x in rows) - 1),
                    total_err_gross=100 * (sum(x["off_gross"] for x in rows) / sum(x["on_gross"] for x in rows) - 1),
                    answers_equal=sum(x["ans_on"] == x["ans_off"] for x in forced if x["ans_off"] is not None),
                    answers_compared=sum(x["ans_off"] is not None for x in forced),
                    over_tol=[(x["idx"], round(x["err_net"], 2)) for x in bad])
        print(json.dumps(summ, indent=1))
        if args.report:
            json.dump(dict(summary=summ, fit=dict(a=a, b=b, prefill_tok_s=pp), rows=rows), open(args.report, "w"), indent=1)


if __name__ == "__main__":
    main()
