"""Morphology visualization: capsule silhouettes, parameter evolution, and
sensitivity distributions. Works for v1 and v2 (both expose .morphology())."""

from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon


def _neuron_polygon(length, girth, curvature, orientation):
    n = 24
    s = np.linspace(0.0, 1.0, n)
    cx = length * s
    cy = curvature * (length ** 2) * (s ** 2) * 0.5
    dx, dy = np.gradient(cx), np.gradient(cy)
    norm = np.hypot(dx, dy) + 1e-9
    nx, ny = -dy / norm, dx / norm
    half = 0.5 * girth
    left = np.stack([cx + nx * half, cy + ny * half], 1)
    right = np.stack([cx - nx * half, cy - ny * half], 1)
    body = np.concatenate([left, right[::-1]], 0)
    glans_c = np.array([cx[-1], cy[-1]]); glans_r = 0.62 * girth
    c, sn = np.cos(orientation), np.sin(orientation)
    R = np.array([[c, -sn], [sn, c]])
    return body @ R.T, glans_c @ R.T, glans_r


def plot_layer_morphology(morph, ax, title="", max_neurons=12):
    L, G = morph["length"].numpy(), morph["girth"].numpy()
    K, T = morph["curvature"].numpy(), morph["orientation"].numpy()
    S = morph["sensitivity"].numpy()
    k = min(max_neurons, len(L)); cols = min(6, k); rows = int(np.ceil(k / cols))
    cmap = plt.get_cmap("viridis"); smax = max(float(S.max()), 1e-6)
    # normalize lengths for display so big-L units don't blow out the panel
    Ld = 1.0 + 1.5 * (L - L.min()) / (np.ptp(L) + 1e-9)
    Gd = 0.4 + 1.0 * (G - G.min()) / (np.ptp(G) + 1e-9)
    for i in range(k):
        gx, gy = (i % cols) * 3.0, -(i // cols) * 3.0
        body, gc, gr = _neuron_polygon(Ld[i], Gd[i], np.clip(K[i], -2, 2), T[i])
        color = cmap(float(S[i]) / smax)
        ax.add_patch(Polygon(body + [gx, gy], closed=True, facecolor=color,
                             edgecolor="black", linewidth=0.6, alpha=0.85))
        ax.add_patch(Circle(gc + [gx, gy], gr, facecolor=color,
                            edgecolor="black", linewidth=0.6, alpha=0.95))
    ax.set_xlim(-2, cols * 3.0); ax.set_ylim(-rows * 3.0, 3.0)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def snapshot(morphs, epoch, path, suptitle=None):
    n = len(morphs)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5))
    if n == 1:
        axes = [axes]
    for j, (m, ax) in enumerate(zip(morphs, axes)):
        plot_layer_morphology(m, ax, title=f"layer {j} @ epoch {epoch}")
    fig.suptitle(suptitle or f"Neuron morphology @ epoch {epoch}", fontsize=12)
    fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def plot_param_evolution(morph_log, path, layer=0):
    """Mean +/- std of each morphology feature over epochs (one layer)."""
    epochs = [e for e, _ in morph_log]
    keys = ("length", "girth", "curvature", "orientation", "sensitivity")
    fig, ax = plt.subplots(figsize=(8, 5))
    for key in keys:
        means = [m[layer][key].numpy().mean() for _, m in morph_log]
        stds = [m[layer][key].numpy().std() for _, m in morph_log]
        means, stds = np.array(means), np.array(stds)
        ax.plot(epochs, means, label=key)
        ax.fill_between(epochs, means - stds, means + stds, alpha=0.15)
    ax.set_xlabel("epoch"); ax.set_ylabel("value")
    ax.set_title(f"Morphology parameter evolution (layer {layer})")
    ax.legend(); ax.grid(alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)


def plot_sensitivity_distribution(morphs, path):
    fig, axes = plt.subplots(1, len(morphs), figsize=(5 * len(morphs), 4))
    if len(morphs) == 1:
        axes = [axes]
    for j, (m, ax) in enumerate(zip(morphs, axes)):
        ax.hist(m["sensitivity"].numpy(), bins=20, color="C3", alpha=0.8)
        ax.set_title(f"layer {j} sensitivity"); ax.set_xlabel("s"); ax.grid(alpha=0.3)
    fig.suptitle("Sensitivity distribution across neurons")
    fig.savefig(path, dpi=120, bbox_inches="tight"); plt.close(fig)
