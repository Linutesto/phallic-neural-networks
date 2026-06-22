"""Datasets: synthetic (small), tabular, and image (MNIST/Fashion-MNIST).

Every loader returns (Xtr, ytr), (Xte, yte) as tensors, standardized, with a
fixed split for reproducibility. Image sets are pulled once from OpenML and
cached to ./data as .npz.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from sklearn.datasets import (load_breast_cancer, load_digits, load_wine,
                              make_circles, make_moons)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CACHE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
os.makedirs(CACHE, exist_ok=True)


def _pack(Xtr, Xte, ytr, yte, device):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    t = lambda a, d: torch.tensor(a, dtype=d, device=device)
    return ((t(Xtr, torch.float32), t(ytr, torch.long)),
            (t(Xte, torch.float32), t(yte, torch.long)))


def _split(X, y, seed, device, test_size=0.25):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                          random_state=seed, stratify=y)
    return _pack(Xtr, Xte, ytr, yte, device)


# ---- synthetic small ---------------------------------------------------------
def xor(seed=0, device="cpu", n=2000, noise=0.1):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, (n, 2))
    y = ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)
    X = X + rng.normal(0, noise, X.shape)
    return _split(X, y, seed, device)


def two_moons(seed=0, device="cpu", n=2000, noise=0.2):
    X, y = make_moons(n_samples=n, noise=noise, random_state=seed)
    return _split(X, y, seed, device)


def circles(seed=0, device="cpu", n=2000, noise=0.12, factor=0.5):
    X, y = make_circles(n_samples=n, noise=noise, factor=factor, random_state=seed)
    return _split(X, y, seed, device)


def spirals(seed=0, device="cpu", n=2000, noise=0.18, turns=2.0):
    rng = np.random.default_rng(seed)
    m = n // 2
    th = np.sqrt(rng.uniform(0, 1, m)) * turns * 2 * np.pi
    r = th / (turns * 2 * np.pi)
    a = np.c_[r * np.cos(th), r * np.sin(th)] + rng.normal(0, noise, (m, 2))
    b = np.c_[-r * np.cos(th), -r * np.sin(th)] + rng.normal(0, noise, (m, 2))
    X = np.vstack([a, b]); y = np.r_[np.zeros(m), np.ones(m)].astype(int)
    return _split(X, y, seed, device)


# ---- tabular -----------------------------------------------------------------
def breast_cancer(seed=0, device="cpu"):
    d = load_breast_cancer(); return _split(d.data, d.target, seed, device)


def wine(seed=0, device="cpu"):
    d = load_wine(); return _split(d.data, d.target, seed, device)


def digits(seed=0, device="cpu"):
    d = load_digits(); return _split(d.data, d.target, seed, device)


# ---- image (OpenML, cached) --------------------------------------------------
def _openml_image(name, openml_id, seed, device, n_train=10000, n_test=2000):
    path = os.path.join(CACHE, f"{name}.npz")
    if not os.path.exists(path):
        from sklearn.datasets import fetch_openml
        print(f"  downloading {name} from OpenML (one-time)...")
        ds = fetch_openml(data_id=openml_id, as_frame=False, parser="liac-arff")
        X = ds.data.astype(np.float32) / 255.0
        y = ds.target.astype(int)
        np.savez_compressed(path, X=X, y=y)
    z = np.load(path)
    X, y = z["X"], z["y"]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    tr, te = idx[:n_train], idx[n_train:n_train + n_test]
    # standardize using train stats; images already in [0,1]
    return _pack(X[tr], X[te], y[tr], y[te], device)


def mnist(seed=0, device="cpu", **kw):
    return _openml_image("mnist", 554, seed, device, **kw)


def fashion_mnist(seed=0, device="cpu", **kw):
    return _openml_image("fashion_mnist", 40996, seed, device, **kw)


DATASETS = {
    "xor": xor, "two_moons": two_moons, "circles": circles, "spirals": spirals,
    "breast_cancer": breast_cancer, "wine": wine, "digits": digits,
    "mnist": mnist, "fashion_mnist": fashion_mnist,
}

# metadata: (in_features, num_classes, group)
META = {
    "xor": (2, 2, "small"), "two_moons": (2, 2, "small"),
    "circles": (2, 2, "small"), "spirals": (2, 2, "small"),
    "breast_cancer": (30, 2, "tabular"), "wine": (13, 3, "tabular"),
    "digits": (64, 10, "tabular"),
    "mnist": (784, 10, "image"), "fashion_mnist": (784, 10, "image"),
}
