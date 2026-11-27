"""Jetson energy per problem as a function of token position, for estimating runs that were not made on the Jetson.

Calibration: the online 32k runs on the Jetson (MAXN_SUPER, llama.cpp, --parallel 1, idx 0-99) of BF16, Q4_K_M and
Q3_K_M. For every problem the tegrastats samples (VDD_IN, 100 ms) between t_start and t_end are mapped to token
positions: prefill = [0, prompt_ms]; decode time u is mapped to position p by inverting the run's decode-time fit
T(p) = (a p + b p^2 / 2) ms (a + b p = ms/token at position p, least squares on mean ms/token vs n/2, as
jetson/scripts/offline_force.py), scaled per problem so that its last token lands at its end. Gross energy and time
are then summed per 1024-token position bin over all problems, giving mJ/token and ms/token per bin (pooled over the
problems that reach the bin). Net = gross - idle power (same model, same boot) x time.

Estimate of one problem with n generated tokens: prefill (mean of the calibration run) + sum over bins of the bin's
cost x the tokens of the problem in that bin. A forced problem (budget B, forced string of nf tokens, k answer tokens):
the first B tokens as above, then a re-prefill of prompt + B + nf tokens at the run's mean prefill speed and at the
power of bin B, then k tokens at bin B's cost (the second request of eval_power.py / generate_gguf.py, cache_prompt
off). This is the offline_force.py model made position-generic so it applies to token counts from another engine.
  .venv-analysis/bin/python analysis/energy_model.py      # prints the validation on the Jetson's own runs
"""
import json
import os
import sys

import numpy as np

from common import JR, P15, ROOT, load

sys.path.insert(0, os.path.join(ROOT, "jetson"))
from power import parse  # noqa: E402

BIN = 1024
CAL = {"BF16": (P15 + "BF16-32k", P15 + "BF16"), "Q4_K_M": (P15 + "Q4_K_M-32k", P15 + "Q4_K_M"),
       "Q3_K_M": (P15 + "Q3_K_M-32k", P15 + "Q3_K_M")}


def samples(cfg):
    out = []
    for line in open(os.path.join(JR, cfg, "tegrastats.log")):
        t, _, rest = line.partition(" ")
        p = parse(rest)
        if p:
            out.append((float(t), p["total"] / 1000))
    return np.array(out)


class Model:
    def __init__(self, prec):
        cfg, idle_name = CAL[prec]
        self.prec, self.cfg = prec, cfg
        self.idle_w = json.load(open(os.path.join(ROOT, "jetson", "idle", idle_name + ".json")))["idle_mW"]["total"] / 1000
        recs = load(cfg)
        S = samples(cfg)
        xs = np.array([r["timings"]["predicted_n"] / 2 for r in recs.values()])
        ys = np.array([r["timings"]["predicted_per_token_ms"] for r in recs.values()])
        b, a = np.polyfit(xs, ys, 1)
        self.a, self.b = a, b
        self.pp = np.mean([r["timings"]["prompt_per_second"] for r in recs.values()])
        nb = 33
        E, T, N = np.zeros(nb), np.zeros(nb), np.zeros(nb)
        pre_e, pre_t = [], []
        T_fit = lambda p: (a * p + b * p * p / 2) / 1000
        grid = np.arange(0, 33 * BIN + 1)
        Tg = T_fit(grid)
        for r in recs.values():
            t0, t1, n = r["t_start"], r["t_end"], r["output_tokens"]
            ps = r["timings"]["prompt_ms"] / 1000
            m = (S[:, 0] >= t0) & (S[:, 0] <= t1)
            ts, ws = S[m, 0] - t0, S[m, 1]
            dt = np.diff(np.concatenate([ts, [t1 - t0]]))           # each sample holds until the next one
            pre = ts < ps
            pre_e.append((ws[pre] * dt[pre]).sum()); pre_t.append(ps)
            u = ts[~pre] - ps
            scale = (t1 - t0 - ps) / T_fit(n)
            pos = np.interp(u / scale, Tg, grid)
            k = np.minimum((pos // BIN).astype(int), nb - 1)
            np.add.at(E, k, ws[~pre] * dt[~pre])
            np.add.at(T, k, dt[~pre])
            full, rest = divmod(n, BIN)
            N[:full] += BIN
            if full < nb:
                N[full] += rest
        self.n_bins = int(np.max(np.nonzero(N)[0]) + 1)
        N[N == 0] = np.nan
        self.e_gross = E / N            # J/token per bin
        self.t_tok = T / N              # s/token per bin
        self.problems_in_bin = np.array([sum(r["output_tokens"] > k * BIN for r in recs.values()) for k in range(nb)])
        self.pre_e, self.pre_t = float(np.mean(pre_e)), float(np.mean(pre_t))

    def bin_of(self, p):
        return min(int(p // BIN), self.n_bins - 1)

    def decode(self, n):
        """gross J and s for generating tokens 0..n-1"""
        full, rest = divmod(int(n), BIN)
        e = np.nansum(self.e_gross[:full] * BIN) + (self.e_gross[self.bin_of(n)] * rest if rest else 0)
        t = np.nansum(self.t_tok[:full] * BIN) + (self.t_tok[self.bin_of(n)] * rest if rest else 0)
        return e, t

    def estimate(self, n_tokens, forced=False, budget=None, n_force=0, k=0, prompt_tokens=None):
        """-> (gross J, net J, seconds) for one problem"""
        e, t = self.pre_e, self.pre_t
        if not forced:
            de, dt = self.decode(n_tokens)
            e, t = e + de, t + dt
        else:
            de, dt = self.decode(budget)
            kb = self.bin_of(budget)
            w = self.e_gross[kb] / self.t_tok[kb]                    # power at position B
            pt = prompt_tokens if prompt_tokens is not None else self.pre_t * self.pp
            t_re = (pt + budget + n_force) / self.pp
            e = e + de + w * t_re + k * self.e_gross[kb]
            t = t + dt + t_re + k * self.t_tok[kb]
        return e, e - self.idle_w * t, t


def validate(model, cfg):
    recs = load(cfg)
    g, n, mg, mn = [], [], [], []
    for r in recs.values():
        if r.get("forced"):
            nf = r["output_tokens"] - r["budget"] - r["answer_tokens"]
            eg, en, _ = model.estimate(None, True, r["budget"], nf, r["answer_tokens"], r["prompt_tokens"])
        else:
            eg, en, _ = model.estimate(r["output_tokens"])
        g.append(eg); n.append(en)
        mg.append(r["energy_J"]["total"]); mn.append(r["energy_net_J"]["total"])
    g, n, mg, mn = map(np.array, (g, n, mg, mn))
    per = 100 * (n / mn - 1)
    c = sum(r["correct"] for r in recs.values())
    return dict(cfg=cfg, total_net=100 * (n.sum() / mn.sum() - 1), total_gross=100 * (g.sum() / mg.sum() - 1),
                med_abs=float(np.median(np.abs(per))), p90_abs=float(np.percentile(np.abs(per), 90)),
                max_abs=float(np.max(np.abs(per))), net_jc_est=n.sum() / c, net_jc_meas=mn.sum() / c,
                gross_jc_est=g.sum() / c, gross_jc_meas=mg.sum() / c)


if __name__ == "__main__":
    for prec, checks in [("BF16", [P15 + "BF16-32k", P15 + "BF16-force8k"]),
                         ("Q4_K_M", [P15 + "Q4_K_M-32k", P15 + "Q4_K_M-force8k", P15 + "Q4_K_M-force8k-MAXN_SUPER"]),
                         ("Q3_K_M", [P15 + "Q3_K_M-32k"])]:
        m = Model(prec)
        print(f"{prec}: idle {m.idle_w:.2f} W, decode {m.a:.2f} + {m.b * 1000:.3f}e-3*p ms/tok, prefill {m.pp:.0f} tok/s, "
              f"bins {m.n_bins}; mJ/tok gross by bin (0,4,8,16,31): "
              + ", ".join(f"{1000 * m.e_gross[k]:.0f}" for k in (0, 4, 8, 16, 31)))
        for c in checks:
            v = validate(m, c)
            print(f"   {c.replace(P15, '')}: total net {v['total_net']:+.2f} %, gross {v['total_gross']:+.2f} %; per problem "
                  f"|err| median {v['med_abs']:.1f} %, p90 {v['p90_abs']:.1f} %, max {v['max_abs']:.1f} %; "
                  f"net J/correct {v['net_jc_est']:.0f} vs {v['net_jc_meas']:.0f}")
