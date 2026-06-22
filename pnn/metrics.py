"""Quantitative metrics on neuron morphology.

These let us ask, skeptically: do the morphology params actually *differentiate*
neurons (suggesting a useful heterogeneous inductive bias), or do they collapse
to a near-constant (suggesting they are dead weight)?
"""

from __future__ import annotations

import numpy as np
import torch


def _stack(morphs, key):
    return torch.cat([m[key] for m in morphs]).numpy()


def diversity(morphs: list[dict]) -> dict:
    """Per-feature coefficient of variation (std/|mean|) across all neurons.

    CV ~ 0  => the feature is effectively constant (no per-neuron specialization)
    CV large => neurons genuinely specialize along that morphological axis.
    """
    out = {}
    for key in ("length", "girth", "curvature", "orientation", "sensitivity"):
        v = _stack(morphs, key)
        mean, std = float(np.mean(v)), float(np.std(v))
        out[key] = {
            "mean": mean, "std": std,
            "cv": float(std / (abs(mean) + 1e-8)),
            "min": float(v.min()), "max": float(v.max()),
        }
    return out


def effective_dimensionality(morphs: list[dict]) -> float:
    """Participation ratio of the per-neuron morphology vectors.

    Stacks each neuron's 5 morphology values into a matrix and returns the
    participation ratio of its covariance eigenvalues (1..5). Near 1 => neurons
    vary along a single axis; near 5 => they exploit the full morphology space.
    """
    feats = np.stack([_stack(morphs, k) for k in
                      ("length", "girth", "curvature", "orientation", "sensitivity")], axis=1)
    feats = (feats - feats.mean(0)) / (feats.std(0) + 1e-8)
    cov = np.cov(feats.T)
    ev = np.clip(np.linalg.eigvalsh(cov), 0, None)
    if ev.sum() <= 0:
        return 0.0
    return float((ev.sum() ** 2) / (np.square(ev).sum() + 1e-12))
