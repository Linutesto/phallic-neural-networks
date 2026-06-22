"""Training loop, PNN-vs-MLP comparison, and plotting."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .morphology import snapshot


def accuracy(model, X, y) -> float:
    model.eval()
    with torch.no_grad():
        pred = model(X).argmax(1)
        return (pred == y).float().mean().item()


def train_model(model, train, test, epochs=300, lr=0.01, weight_decay=0.0,
                snapshot_epochs=None, snapshot_prefix=None, log_every=50):
    """Train ``model`` and return per-epoch history dict.

    If ``snapshot_epochs`` and ``snapshot_prefix`` are given and the model has a
    ``.morphologies()`` method, morphology images are written at those epochs.
    """
    Xtr, ytr = train
    Xte, yte = test
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    hist = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    can_snap = snapshot_epochs and snapshot_prefix and hasattr(model, "morphologies")

    for epoch in range(epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(Xtr)
        loss = loss_fn(out, ytr)
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            test_loss = loss_fn(model(Xte), yte).item()
        hist["train_loss"].append(loss.item())
        hist["test_loss"].append(test_loss)
        hist["train_acc"].append(accuracy(model, Xtr, ytr))
        hist["test_acc"].append(accuracy(model, Xte, yte))

        if can_snap and epoch in snapshot_epochs:
            snapshot(model, epoch, f"{snapshot_prefix}_epoch{epoch:04d}.png")
        if log_every and epoch % log_every == 0:
            print(f"  epoch {epoch:4d} | train_loss {loss.item():.4f} "
                  f"| test_acc {hist['test_acc'][-1]:.4f}")

    return hist


def plot_curves(hist_pnn, hist_mlp, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ep = range(len(hist_pnn["train_loss"]))

    axes[0].plot(ep, hist_pnn["train_loss"], label="PNN train", color="C3")
    axes[0].plot(ep, hist_pnn["test_loss"], "--", label="PNN test", color="C3")
    axes[0].plot(ep, hist_mlp["train_loss"], label="MLP train", color="C0")
    axes[0].plot(ep, hist_mlp["test_loss"], "--", label="MLP test", color="C0")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("cross-entropy")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(ep, hist_pnn["test_acc"], label="PNN test acc", color="C3")
    axes[1].plot(ep, hist_mlp["test_acc"], label="MLP test acc", color="C0")
    axes[1].set_title("Test accuracy")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("accuracy")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(); axes[1].grid(alpha=0.3)

    fig.suptitle("Phallic Neural Network vs. MLP baseline", fontsize=13)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_decision_boundaries(pnn, mlp, train, test, path):
    """Visualize learned decision boundaries (2D inputs only)."""
    Xtr, ytr = train
    Xte, yte = test
    X = torch.cat([Xtr, Xte]).cpu().numpy()
    y = torch.cat([ytr, yte]).cpu().numpy()
    device = Xtr.device

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 250),
                         np.linspace(y_min, y_max, 250))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32,
                        device=device)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, model, name in [(axes[0], pnn, "PNN"), (axes[1], mlp, "MLP")]:
        model.eval()
        with torch.no_grad():
            zz = model(grid).argmax(1).cpu().numpy().reshape(xx.shape)
        ax.contourf(xx, yy, zz, alpha=0.3, cmap="coolwarm", levels=1)
        ax.scatter(X[:, 0], X[:, 1], c=y, s=8, cmap="coolwarm", edgecolors="k",
                   linewidths=0.2)
        ax.set_title(f"{name} decision boundary")
        ax.set_xticks([]); ax.set_yticks([])
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
