"""Scaling study: does the PNN inductive bias help/hurt more as size grows?

Sweep width tiers (=> param budgets from ~1k to ~1M) on digits and
fashion_mnist, comparing PNN v2 against the strongest MLP baseline (GELU/SiLU)
at matched width. Plot accuracy and train-time vs parameter count.

Run:  python experiments/run_scaling.py
Out:  outputs/scaling.json
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pnn import build_model, count_params, DATASETS, META
from pnn.engine import train_once

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CONFIGS = {
    # dataset: (widths, epochs, batch, lr, seeds)
    "digits":        ([8, 24, 64, 160, 400], 250, None, 3e-3, 3),
    "fashion_mnist": ([16, 48, 128, 320, 768], 25, 256, 2e-3, 2),
}
MODELS = ["pnn_v2", "mlp_gelu", "mlp_silu"]


def main():
    results = {}
    for ds, (widths, epochs, batch, lr, nseeds) in CONFIGS.items():
        in_f, n_cls, _ = META[ds]
        results[ds] = {}
        print(f"\n=== scaling: {ds} ===")
        for kind in MODELS:
            row = []
            for w in widths:
                hidden = [w, w]
                accs, times, params = [], [], None
                for s in range(nseeds):
                    torch.manual_seed(s)
                    tr, te = DATASETS[ds](seed=s, device=DEVICE)
                    model = build_model(kind, in_f, hidden, n_cls).to(DEVICE)
                    params = count_params(model)
                    out = train_once(model, tr, te, epochs=epochs, batch_size=batch,
                                     lr=lr, device=DEVICE, seed=s)
                    accs.append(out["best_acc"]); times.append(out["train_time_s"])
                row.append({"width": w, "params": params,
                            "acc_mean": float(np.mean(accs)),
                            "acc_std": float(np.std(accs)),
                            "time_s": float(np.mean(times))})
                print(f"  {kind:9s} w={w:4d} params={params:>8d} "
                      f"acc={np.mean(accs):.4f} ({np.mean(times):.1f}s)")
            results[ds][kind] = row
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/scaling.json", "w") as f:
            json.dump(results, f, indent=2)
    print("\nSaved outputs/scaling.json")


if __name__ == "__main__":
    main()
