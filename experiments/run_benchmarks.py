"""Main benchmark: PNN (v1, v2) vs MLP (relu/gelu/silu/tanh) across all datasets.

For each dataset we compare, at the SAME hidden width (width-matched), every
model type, plus a parameter-matched GELU-MLP (widened to PNN v2's param count).
Multiple seeds; we report mean +/- std of best test accuracy.

Run:  python experiments/run_benchmarks.py
Out:  outputs/results.json
"""

from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pnn import build_model, count_params, matched_mlp_hidden, DATASETS, META
from pnn.engine import train_once

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# per-group training config: (hidden_width, depth, epochs, batch, lr, seeds)
GROUP_CFG = {
    "small":   dict(width=32,  depth=2, epochs=300, batch=None, lr=3e-3, seeds=5),
    "tabular": dict(width=64,  depth=2, epochs=300, batch=None, lr=3e-3, seeds=5),
    "image":   dict(width=128, depth=2, epochs=30,  batch=256,  lr=2e-3, seeds=3),
}

MODELS = ["pnn_v2", "pnn_v1", "mlp_relu", "mlp_gelu", "mlp_silu", "mlp_tanh"]


def run_dataset(name):
    in_f, n_cls, group = META[name]
    cfg = GROUP_CFG[group]
    hidden = [cfg["width"]] * cfg["depth"]
    seeds = list(range(cfg["seeds"]))
    print(f"\n=== {name} ({group}) in={in_f} cls={n_cls} hidden={hidden} "
          f"epochs={cfg['epochs']} seeds={len(seeds)} ===")

    # reference param count from PNN v2 -> build a param-matched GELU MLP
    ref = build_model("pnn_v2", in_f, hidden, n_cls)
    pnn_params = count_params(ref)
    pm_hidden = matched_mlp_hidden(in_f, n_cls, cfg["depth"], pnn_params)
    specs = [(m, hidden) for m in MODELS]
    specs.append(("mlp_gelu_pm", pm_hidden))  # param-matched strong baseline

    results = {}
    for kind, hid in specs:
        base_kind = "mlp_gelu" if kind == "mlp_gelu_pm" else kind
        accs, times = [], []
        for s in seeds:
            torch.manual_seed(s)
            data_tr, data_te = DATASETS[name](seed=s, device=DEVICE)
            model = build_model(base_kind, in_f, hid, n_cls).to(DEVICE)
            out = train_once(model, data_tr, data_te, epochs=cfg["epochs"],
                             batch_size=cfg["batch"], lr=cfg["lr"],
                             device=DEVICE, seed=s)
            accs.append(out["best_acc"]); times.append(out["train_time_s"])
        import numpy as np
        results[kind] = {
            "hidden": hid, "params": count_params(model),
            "acc_mean": float(np.mean(accs)), "acc_std": float(np.std(accs)),
            "accs": accs, "time_s": float(np.mean(times)),
        }
        print(f"  {kind:14s} params={results[kind]['params']:>7d}  "
              f"acc={results[kind]['acc_mean']:.4f} +/- {results[kind]['acc_std']:.4f}"
              f"  ({results[kind]['time_s']:.1f}s/run)")
    return results


def main():
    order = ["xor", "two_moons", "circles", "spirals",
             "breast_cancer", "wine", "digits", "mnist", "fashion_mnist"]
    sel = sys.argv[1:] or order
    os.makedirs("outputs", exist_ok=True)
    # merge with any existing results so partial runs accumulate (don't clobber)
    all_results = {}
    if os.path.exists("outputs/results.json"):
        with open("outputs/results.json") as f:
            all_results = json.load(f)
    for name in sel:
        all_results[name] = run_dataset(name)
        # keep canonical dataset ordering on disk
        ordered = {k: all_results[k] for k in order if k in all_results}
        with open("outputs/results.json", "w") as f:
            json.dump(ordered, f, indent=2)
    print("\nSaved outputs/results.json")


if __name__ == "__main__":
    main()
