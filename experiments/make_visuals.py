"""Train representative PNNs and emit all morphology visualizations + diversity
metrics. Also renders benchmark / scaling / ablation summary plots from the
saved JSON results.

Run:  python experiments/make_visuals.py
Out:  outputs/*.png, outputs/diversity.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pnn import build_model, DATASETS, META
from pnn.engine import train_once
from pnn import morphology as viz
from pnn.metrics import diversity, effective_dimensionality

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "outputs"


def morphology_visuals():
    """Train PNN v2 on spirals (curved -> morphology most likely to engage)."""
    div_report = {}
    for ds, epochs in [("spirals", 300), ("fashion_mnist", 30)]:
        in_f, n_cls, group = META[ds]
        width = 32 if group == "small" else 128
        tr, te = DATASETS[ds](seed=0, device=DEVICE)
        model = build_model("pnn_v2", in_f, [width, width], n_cls).to(DEVICE)
        batch = None if group == "small" else 256
        out = train_once(model, tr, te, epochs=epochs, batch_size=batch,
                         lr=3e-3 if group == "small" else 2e-3,
                         device=DEVICE, seed=0, record_morph=True)
        log = out["morph_log"]
        snaps = sorted({0, epochs // 3, 2 * epochs // 3, epochs - 1})
        for e in snaps:
            viz.snapshot(log[e][1], e, f"{OUT}/morph_{ds}_epoch{e:04d}.png",
                         suptitle=f"{ds}: neuron morphology @ epoch {e}")
        viz.plot_param_evolution(log, f"{OUT}/param_evolution_{ds}.png")
        viz.plot_sensitivity_distribution(model.morphologies(),
                                          f"{OUT}/sensitivity_dist_{ds}.png")
        div = diversity(model.morphologies())
        div["_effective_dimensionality"] = effective_dimensionality(model.morphologies())
        div["_final_acc"] = out["best_acc"]
        div_report[ds] = div
        print(f"{ds}: acc={out['best_acc']:.4f} eff_dim="
              f"{div['_effective_dimensionality']:.2f}")
        for k in ("length", "girth", "curvature", "orientation", "sensitivity"):
            print(f"    {k:12s} mean={div[k]['mean']:+.3f} cv={div[k]['cv']:.3f}")
    with open(f"{OUT}/diversity.json", "w") as f:
        json.dump(div_report, f, indent=2)


def bench_plot():
    with open(f"{OUT}/results.json") as f:
        R = json.load(f)
    datasets = list(R.keys())
    models = ["pnn_v2", "pnn_v1", "mlp_relu", "mlp_gelu", "mlp_silu", "mlp_tanh", "mlp_gelu_pm"]
    fig, ax = plt.subplots(figsize=(13, 5))
    x = np.arange(len(datasets)); w = 0.115
    for i, m in enumerate(models):
        means = [R[d][m]["acc_mean"] for d in datasets]
        errs = [R[d][m]["acc_std"] for d in datasets]
        ax.bar(x + (i - 3) * w, means, w, yerr=errs, capsize=2, label=m)
    ax.set_xticks(x); ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.set_ylabel("best test accuracy"); ax.set_ylim(0.5, 1.02)
    ax.set_title("PNN vs MLP baselines (width-matched; mean +/- std)")
    ax.legend(ncol=4, fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.savefig(f"{OUT}/benchmark_bars.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def scaling_plot():
    with open(f"{OUT}/scaling.json") as f:
        S = json.load(f)
    fig, axes = plt.subplots(1, len(S), figsize=(7 * len(S), 5))
    if len(S) == 1:
        axes = [axes]
    for ax, (ds, models) in zip(axes, S.items()):
        for m, rows in models.items():
            p = [r["params"] for r in rows]
            a = [r["acc_mean"] for r in rows]
            e = [r["acc_std"] for r in rows]
            ax.errorbar(p, a, yerr=e, marker="o", capsize=3, label=m)
        ax.set_xscale("log"); ax.set_xlabel("parameters")
        ax.set_ylabel("best test accuracy"); ax.set_title(f"scaling: {ds}")
        ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/scaling_curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def ablation_plot():
    with open(f"{OUT}/ablation.json") as f:
        A = json.load(f)
    feats = ["-length", "-girth", "-curvature", "-orientation", "-sensitivity", "all_off"]
    datasets = list(A.keys())
    M = np.array([[A[d][f]["acc_mean"] - A[d]["full"]["acc_mean"] for f in feats]
                  for d in datasets])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    vmax = np.abs(M).max()
    im = ax.imshow(M * 100, cmap="RdBu", vmin=-vmax * 100, vmax=vmax * 100, aspect="auto")
    ax.set_xticks(range(len(feats))); ax.set_xticklabels(feats, rotation=20)
    ax.set_yticks(range(len(datasets))); ax.set_yticklabels(datasets)
    for i in range(len(datasets)):
        for j in range(len(feats)):
            ax.text(j, i, f"{M[i, j]*100:+.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Ablation: accuracy delta (%) vs full PNN v2  (blue=worse w/o feature)")
    fig.colorbar(im, label="delta acc (%)")
    fig.savefig(f"{OUT}/ablation_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    morphology_visuals()
    bench_plot()
    scaling_plot()
    ablation_plot()
    print("\nSaved visuals to outputs/")
