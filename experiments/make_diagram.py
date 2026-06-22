"""Render an architecture diagram of the PNN v2 unit -> outputs/architecture.png."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    fig, (axd, axc) = plt.subplots(1, 2, figsize=(14, 5.2),
                                   gridspec_kw={"width_ratios": [1.15, 1]})

    # ---- left: computation graph ----
    axd.axis("off"); axd.set_xlim(0, 10); axd.set_ylim(0, 10)

    def box(x, y, w, h, text, fc):
        axd.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec="black", lw=1.2))
        axd.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        axd.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", lw=1.3))

    box(0.3, 4.3, 1.6, 1.4, "x", "#eef")
    box(2.5, 4.3, 2.0, 1.4, "z = Wx + b\n(linear)", "#dde")
    box(5.1, 4.3, 2.0, 1.4, "u = s·z\n(sensitivity s)", "#fde")
    arrow(1.9, 5.0, 2.5, 5.0); arrow(4.5, 5.0, 5.1, 5.0)

    box(7.6, 6.7, 2.2, 1.3, "shaft = L·u·σ(c·u)\nlength L, curvature c", "#fdd")
    box(7.6, 4.35, 2.2, 1.3, "glans = exp(−½((u−t)/G)²)\ngirth G, orient t", "#dfd")
    box(7.6, 2.0, 2.2, 1.3, "base  b₀", "#eee")
    arrow(7.1, 5.2, 7.6, 7.3); arrow(7.1, 5.0, 7.6, 5.0); arrow(7.1, 4.8, 7.6, 2.7)

    axd.text(5, 0.6, "y = shaft + glans + base", ha="center", fontsize=11,
             bbox=dict(boxstyle="round", fc="#ffd", ec="black"))
    arrow(8.7, 1.9, 6.2, 1.0); arrow(8.7, 4.3, 6.2, 1.1); arrow(8.7, 6.6, 6.2, 1.2)
    axd.set_title("PNN v2 unit — computation graph", fontsize=12)

    # ---- right: the activation shape ----
    u = np.linspace(-6, 6, 400)
    for c, G, t, lbl in [(1.0, 1.0, 0.0, "L=1 c=1 G=1 t=0"),
                         (3.0, 0.6, 1.5, "L=1 c=3 G=0.6 t=1.5"),
                         (0.3, 2.0, -2.0, "L=1 c=0.3 G=2 t=-2")]:
        shaft = 1.0 * u * (1 / (1 + np.exp(-c * u)))
        glans = np.exp(-0.5 * ((u - t) / G) ** 2)
        axc.plot(u, shaft + glans, label=lbl)
    axc.axhline(0, color="k", lw=0.5); axc.axvline(0, color="k", lw=0.5)
    axc.set_xlabel("u = s·z"); axc.set_ylabel("activation P(u)")
    axc.set_title("Per-neuron activation (ridge + bump) for 3 morphologies")
    axc.legend(fontsize=8); axc.grid(alpha=0.3)

    fig.savefig("outputs/architecture.png", dpi=120, bbox_inches="tight")
    print("Saved outputs/architecture.png")


if __name__ == "__main__":
    main()
