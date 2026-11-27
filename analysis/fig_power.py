"""Power vs time on the Jetson for one problem (tegrastats VDD_IN, 100 ms samples, 1 s centred moving average).
  fig_power_modes:  1.5B Q4_K_M force8k, idx 11 in MAXN_SUPER / 25W / 15W / 10W (5295 / 5295 / 5276 / 5276 tokens)
  fig_power_models: 1.5B vs 7B Q4_K_M force8k MAXN_SUPER, idx 78 (2922 vs 2871 tokens)
Dashed lines: idle power of that model and mode (measure_idle.py). Read-only.
"""
import json
import os
import sys

import numpy as np

import style
from common import JR, P15, P7, ROOT, load

sys.path.insert(0, os.path.join(ROOT, "jetson"))
from power import parse  # noqa: E402

plt = style.plt


def trace(cfg, idx):
    r = load(cfg)[idx]
    t0, t1 = r["t_start"], r["t_end"]
    ts, ws = [], []
    with open(os.path.join(JR, cfg, "tegrastats.log")) as f:
        for line in f:
            t = float(line[:line.index(" ")])
            if t < t0 - 1:
                continue
            if t > t1 + 1:
                break
            if t0 <= t <= t1:
                p = parse(line.split(" ", 1)[1])
                if p:
                    ts.append(t - t0)
                    ws.append(p["total"] / 1000)
    ws = np.convolve(ws, np.ones(10) / 10, mode="same")     # 10 x 100 ms
    return np.array(ts[5:-5]), ws[5:-5], r


def idle(name):
    return json.load(open(os.path.join(ROOT, "jetson", "idle", name + ".json")))["idle_mW"]["total"] / 1000


def modes():
    fig, ax = plt.subplots(figsize=(style.COL_W, 2.1))
    dy = {"MAXN_SUPER": 0, "25W": 0.7, "15W": -0.5, "10W": -0.6}     # label nudges (W) against collisions
    for md in ["MAXN_SUPER", "25W", "15W", "10W"]:
        t, w, r = trace(P15 + "Q4_K_M-force8k-" + md, 11)
        c = style.MODE[md]
        ax.plot(t, w, color=c, lw=0.9)
        ax.axhline(idle(P15 + "Q4_K_M-" + md), color=c, lw=0.7, ls=(0, (3, 2)))
        ax.annotate(f"{md}  {np.mean(w):.1f} W", (t[-1], np.mean(w) + dy[md]), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=7, color=style.TEXT)
        print(md, r["output_tokens"], round(t[-1]), "s", round(float(np.mean(w)), 2), "W")
    ax.text(400, 6.85, "idle: 6.7 W (MAXN_SUPER, 25W, 15W)", fontsize=6.5, color=style.TEXT2, ha="right", va="bottom")
    ax.text(400, 5.55, "idle: 5.7 W (10W)", fontsize=6.5, color=style.TEXT2, ha="right", va="top")
    ax.set_xlabel("time since request start (s)")
    ax.set_ylabel("module power VDD_IN (W)")
    ax.set_ylim(0, 20)
    ax.set_xlim(0, None)
    ax.margins(x=0)
    fig.subplots_adjust(right=0.78)
    style.save(fig, "fig_power_modes")


def models():
    fig, ax = plt.subplots(figsize=(style.COL_W, 2.0))
    pos = {"1.5B": (-4, -6, "top"), "7B": (-4, 6, "bottom")}
    for m, cfg, idl in [("1.5B", P15 + "Q4_K_M-force8k-MAXN_SUPER", P15 + "Q4_K_M-MAXN_SUPER"),
                        ("7B", P7 + "Q4_K_M-force8k-MAXN_SUPER", P7 + "Q4_K_M-MAXN_SUPER")]:
        t, w, r = trace(cfg, 78)
        c = style.MODEL[m]
        ax.plot(t, w, color=c, lw=0.9)
        ax.axhline(idle(idl), color=c, lw=0.7, ls=(0, (3, 2)))
        e = r["energy_J"]["total"]
        ax.annotate(f"{m}: {r['output_tokens']} tok, {t[-1]:.0f} s,\n{np.mean(w):.1f} W, {e / 1000:.1f} kJ",
                    (t[-1], np.mean(w)), xytext=pos[m][:2], textcoords="offset points", ha="right", va=pos[m][2],
                    fontsize=7, color=style.TEXT)
        print(m, r["output_tokens"], round(t[-1]), "s", round(float(np.mean(w)), 2), "W", e)
    ax.text(5, 6.0, "idle (dashed): 6.7 W (1.5B), 6.8 W (7B)", fontsize=6.5, color=style.TEXT2, va="top")
    ax.set_xlabel("time since request start (s)")
    ax.set_ylabel("module power VDD_IN (W)")
    ax.set_ylim(0, 30)
    ax.set_xlim(0, None)
    style.save(fig, "fig_power_models")


if __name__ == "__main__":
    modes()
    models()
