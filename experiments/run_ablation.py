"""Ablation: contribution of each morphology feature in PNN v2.

Leave-one-out (remove length / girth / curvature / orientation / sensitivity)
plus an all-off floor, on a spread of datasets. A feature that "matters" should
drop accuracy when removed; one that is redundant won't move the needle.

Run:  python experiments/run_ablation.py
Out:  outputs/ablation.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pnn import build_model, DATASETS, META
from pnn.layers import PhallicLayerV2
from pnn.engine import train_once

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FEATURES = list(PhallicLayerV2.FEATURES)

CFG = {
    "small":   dict(width=32, epochs=300, batch=None, lr=3e-3, seeds=5),
    "tabular": dict(width=64, epochs=300, batch=None, lr=3e-3, seeds=5),
    "image":   dict(width=128, epochs=30, batch=256, lr=2e-3, seeds=3),
}
DATASETS_SEL = ["xor", "spirals", "circles", "digits", "fashion_mnist"]


def variants():
    yield ("full", tuple(FEATURES))
    for f in FEATURES:
        yield (f"-{f}", tuple(x for x in FEATURES if x != f))
    yield ("all_off", ())


def run(ds):
    in_f, n_cls, group = META[ds]
    c = CFG[group]; hidden = [c["width"], c["width"]]
    print(f"\n=== ablation: {ds} ({group}) ===")
    res = {}
    for tag, use in variants():
        accs = []
        for s in range(c["seeds"]):
            torch.manual_seed(s)
            tr, te = DATASETS[ds](seed=s, device=DEVICE)
            model = build_model("pnn_v2", in_f, hidden, n_cls, use=use).to(DEVICE)
            out = train_once(model, tr, te, epochs=c["epochs"], batch_size=c["batch"],
                             lr=c["lr"], device=DEVICE, seed=s)
            accs.append(out["best_acc"])
        res[tag] = {"acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs))}
        delta = res[tag]["acc_mean"] - res["full"]["acc_mean"] if tag != "full" else 0.0
        print(f"  {tag:14s} acc={res[tag]['acc_mean']:.4f} +/- {res[tag]['acc_std']:.4f}"
              f"   delta={delta:+.4f}")
    return res


def main():
    out = {}
    for ds in DATASETS_SEL:
        out[ds] = run(ds)
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/ablation.json", "w") as f:
            json.dump(out, f, indent=2)
    print("\nSaved outputs/ablation.json")


if __name__ == "__main__":
    main()
