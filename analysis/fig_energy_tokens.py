"""Net energy per problem vs generated tokens on the Jetson (32k runs, no forcing, MAXN_SUPER).
(a) 1.5B BF16 / Q4_K_M / Q3_K_M; (b) 1.5B vs 7B Q4_K_M. Least-squares line E = a + b*n (b = mJ/token) and R^2;
a quadratic fit E = a + b*n + c*n^2 gives the marginal cost dE/dn = b + 2cn at 2k and 30k tokens.
Writes fig/fig_energy_tokens.{pdf,png} and the fit table analysis/energy_tokens.md. Read-only.
"""
import os

import numpy as np

import style
from common import P15, P7, load

plt = style.plt
SETS = {
    "a": [("BF16", P15 + "BF16-32k", style.PREC["BF16"]), ("Q4_K_M", P15 + "Q4_K_M-32k", style.PREC["W4"]),
          ("Q3_K_M", P15 + "Q3_K_M-32k", style.PREC["W3"])],
    "b": [("1.5B Q4_K_M", P15 + "Q4_K_M-32k", style.MODEL["1.5B"]),
          ("7B Q4_K_M", P7 + "Q4_K_M-32k-MAXN_SUPER", style.MODEL["7B"])],
}


def fit(n, e):
    b, a = np.polyfit(n, e, 1)
    r2 = 1 - ((e - (a + b * n)) ** 2).sum() / ((e - e.mean()) ** 2).sum()
    c2, b2, a2 = np.polyfit(n, e, 2)
    return a, b, r2, (b2 + 2 * c2 * 2000), (b2 + 2 * c2 * 30000)


def main():
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(style.PAGE_W, 2.3))
    for (key, series), ax in zip(SETS.items(), axes):
        for name, cfg, c in series:
            r = load(cfg)
            n = np.array([r[i]["output_tokens"] for i in sorted(r)], float)
            e = np.array([r[i]["energy_net_J"]["total"] for i in sorted(r)], float) / 1000
            a, b, r2, m2, m30 = fit(n, e)
            ax.scatter(n / 1000, e, s=9, color=c, edgecolor="white", linewidth=0.4, alpha=0.9, zorder=3,
                       label=f"{name}: {b * 1e6:.0f} mJ/tok, $R^2$={r2:.3f}")
            xx = np.linspace(0, n.max(), 50)
            ax.plot(xx / 1000, a + b * xx, color=c, lw=1.0, zorder=2)
            rows.append((key, name, len(n), b * 1e6, a * 1000, r2, m2 * 1e6, m30 * 1e6))
        ax.set_xlabel("generated tokens (thousands)")
        ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
        ax.set_title("(a) 1.5B, three precisions" if key == "a" else "(b) 1.5B vs 7B, Q4_K_M", loc="left")
        ax.set_xlim(0, 33.5)
        ax.set_ylim(0, None)
    for ax in axes:
        ax.set_ylabel("net energy per problem (kJ)")
    style.save(fig, "fig_energy_tokens")

    out = ["# Net energy vs generated tokens (Jetson, 32k runs, MAXN_SUPER, 100 problems each)", "",
           "Linear fit E = a + b·n; quadratic fit E = a + b·n + c·n², marginal cost dE/dn at n = 2k and 30k tokens.", "",
           "| panel | config | n | slope b (mJ/token) | intercept a (J) | R² | marginal at 2k (mJ/token) | marginal at 30k (mJ/token) |",
           "|---|---|---|---|---|---|---|---|"]
    out += [f"| {k} | {nm} | {n} | {b:.1f} | {a:.0f} | {r2:.4f} | {m2:.1f} | {m30:.1f} |" for k, nm, n, b, a, r2, m2, m30 in rows]
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "energy_tokens.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
