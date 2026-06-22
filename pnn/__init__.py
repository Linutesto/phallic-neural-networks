"""Phallic Neural Networks — a parody architecture under honest evaluation."""

from .layers import PhallicLayer, PhallicLayerV2, LAYERS
from .models import PhallicNet, MLP, build_model, count_params, matched_mlp_hidden
from .data import DATASETS, META

__all__ = [
    "PhallicLayer", "PhallicLayerV2", "LAYERS",
    "PhallicNet", "MLP", "build_model", "count_params", "matched_mlp_hidden",
    "DATASETS", "META",
]
