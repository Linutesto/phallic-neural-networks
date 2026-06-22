"""Models: PhallicNet (v1/v2), configurable-activation MLP, and matching helpers."""

from __future__ import annotations

import torch
import torch.nn as nn

from .layers import LAYERS, PhallicLayerV2

ACTIVATIONS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class PhallicNet(nn.Module):
    def __init__(self, in_features, hidden, num_classes, version="v2",
                 use=PhallicLayerV2.FEATURES):
        super().__init__()
        Layer = LAYERS[version]
        dims = [in_features] + list(hidden)
        self.layers = nn.ModuleList(
            Layer(dims[i], dims[i + 1], use=use) for i in range(len(hidden))
        )
        self.readout = nn.Linear(dims[-1], num_classes)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.readout(x)

    def morphologies(self):
        return [layer.morphology() for layer in self.layers]


class MLP(nn.Module):
    def __init__(self, in_features, hidden, num_classes, activation="relu"):
        super().__init__()
        Act = ACTIVATIONS[activation]
        layers, prev = [], in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), Act()]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _mlp_params(in_f, hidden, n_cls):
    dims = [in_f] + list(hidden) + [n_cls]
    return sum(dims[i] * dims[i + 1] + dims[i + 1] for i in range(len(dims) - 1))


def matched_mlp_hidden(in_f, n_cls, depth, target_params, activation="relu"):
    """Find equal-width hidden dims (length=depth) whose MLP param count is
    closest to ``target_params``. Used for parameter-matched baselines."""
    best_w, best_err = 1, float("inf")
    for w in range(1, 4096):
        p = _mlp_params(in_f, [w] * depth, n_cls)
        err = abs(p - target_params)
        if err < best_err:
            best_w, best_err = w, err
        if p > target_params * 1.5:
            break
    return [best_w] * depth


def build_model(kind, in_f, hidden, n_cls, **kw):
    """kind: 'pnn_v1','pnn_v2','mlp_relu','mlp_gelu','mlp_silu','mlp_tanh'."""
    if kind == "pnn_v1":
        return PhallicNet(in_f, hidden, n_cls, version="v1", **kw)
    if kind == "pnn_v2":
        return PhallicNet(in_f, hidden, n_cls, version="v2", **kw)
    if kind.startswith("mlp_"):
        return MLP(in_f, hidden, n_cls, activation=kind.split("_")[1])
    raise ValueError(kind)
