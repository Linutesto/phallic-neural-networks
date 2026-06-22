"""Training engine: one fair, shared loop for every model type.

Fairness rules (identical for PNN and every MLP baseline):
  * same optimizer (Adam), LR, weight decay, epochs, batch size
  * same data, same standardization, same seed-controlled init order
  * morphology params are excluded from weight decay (they are not weights);
    to keep it fair, MLP biases are likewise excluded
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn


def _param_groups(model, weight_decay):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # weights of linear maps get decay; biases + all morphology scalars don't
        if p.ndim >= 2 and "weight" in name:
            decay.append(p)
        else:
            no_decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, X, y, loss_fn):
    model.eval()
    logits = model(X)
    loss = loss_fn(logits, y).item()
    acc = (logits.argmax(1) == y).float().mean().item()
    return loss, acc


def train_once(model, train, test, *, epochs=200, lr=3e-3, weight_decay=1e-4,
               batch_size=None, device="cpu", seed=0, record_morph=False,
               log_every=0):
    """Train a single model; return a history dict + final metrics."""
    torch.manual_seed(seed)
    Xtr, ytr = train
    Xte, yte = test
    n = Xtr.shape[0]
    bs = batch_size or n
    opt = torch.optim.Adam(_param_groups(model, weight_decay), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    hist = {"train_loss": [], "test_loss": [], "test_acc": []}
    morph_log = [] if record_morph else None
    best_acc, t0 = 0.0, time.time()

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        ep_loss = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
        tr_loss = ep_loss / n
        te_loss, te_acc = evaluate(model, Xte, yte, loss_fn)
        hist["train_loss"].append(tr_loss)
        hist["test_loss"].append(te_loss)
        hist["test_acc"].append(te_acc)
        best_acc = max(best_acc, te_acc)
        if record_morph and hasattr(model, "morphologies"):
            morph_log.append((epoch, model.morphologies()))
        if log_every and epoch % log_every == 0:
            print(f"    ep {epoch:4d} loss {tr_loss:.4f} acc {te_acc:.4f}")

    return {
        "hist": hist, "morph_log": morph_log,
        "final_acc": hist["test_acc"][-1], "best_acc": best_acc,
        "final_loss": hist["test_loss"][-1],
        "train_time_s": time.time() - t0,
    }


def run_seeds(build_fn, train_fn, seeds, **train_kw):
    """Train ``len(seeds)`` fresh models; return mean/std of best test acc.

    build_fn(seed)->model ; train_fn provides (train,test) tuples via closure.
    """
    accs, finals, times = [], [], []
    for s in seeds:
        model = build_fn(s)
        out = train_fn(model, seed=s, **train_kw)
        accs.append(out["best_acc"])
        finals.append(out["final_acc"])
        times.append(out["train_time_s"])
    accs = np.array(accs)
    return {
        "best_acc_mean": float(accs.mean()), "best_acc_std": float(accs.std()),
        "final_acc_mean": float(np.mean(finals)),
        "time_mean_s": float(np.mean(times)),
        "accs": accs.tolist(),
    }
