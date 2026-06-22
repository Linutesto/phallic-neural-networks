"""
Phallic layers: the original parody unit (v1) and a redesigned unit (v2).

================================================================================
SKEPTIC'S ANALYSIS OF v1  (pnn.layers.PhallicLayer)
================================================================================
v1 activation, with u = s*z and z = Wx+b:

    shaft(u) = L * tanh(u + k*u*tanh(u))
    glans(u) = L * exp(-0.5*((u - t)/G)^2)
    y        = shaft + glans + base

Concrete weaknesses (each motivates a v2 change):

1. REDUNDANT PARAMETERS.
   - sensitivity s multiplies z = Wx+b. Since W is learnable, s is largely
     absorbable into the row-norm of W -> near-redundant degree of freedom.
   - length L scales BOTH shaft and glans, i.e. it is a pure per-neuron output
     gain. In a multilayer net a per-neuron output gain is absorbed by the next
     layer's weights -> redundant. (Ablation should show L ~ free to remove.)
   - orientation t and bias b both translate the operating point -> overlap.
   Net effect: v1 spends ~3 of its 5 morphology scalars on directions the
   linear map already covers, which also makes "parameter-matched" comparisons
   flattering to the PNN (it pays for params it can't really use).

2. SATURATION / VANISHING GRADIENTS.
   Both tanh-shaft and Gaussian-glans saturate (-> const or -> 0) for large |u|.
   This is exactly the pathology ReLU/GELU/SiLU were introduced to avoid. v1
   therefore should scale POORLY with depth/width vs modern activations.

3. NO VARIANCE CONTROL. y = shaft+glans+base has data-dependent scale; nothing
   keeps signal variance stable across layers -> harder optimization at depth.

4. AMORTIZATION. Morphology params are O(width); weights are O(width*fan_in).
   As width / input-dim grow, the morphology share -> 0, so any inductive-bias
   benefit must wash out at scale. Prediction: PNN can only help in the
   narrow / low-dimensional regime.

================================================================================
v2 REDESIGN  (pnn.layers.PhallicLayerV2) -- morphology preserved, math fixed
================================================================================
We keep the five named knobs but give each a single, non-redundant, and
gradient-friendly job:

    u      = s * z                         s>0  (sensitivity = input gain)
    shaft  = L * u * sigmoid(c * u)        L>0 (length=transport gain),
                                           c>0 (curvature = knee sharpness:
                                                c->0 linear, c->inf ReLU)
    glans  = exp(-0.5*((u - t)/G)^2)       G>0 (girth = receptive width),
                                            t  (orientation = receptive center),
                                            amplitude fixed = 1
    y      = shaft + glans + base

Why this is better:
  * The shaft is a SiLU-with-learnable-knee: NON-saturating for u>0, so gradients
    survive at scale (fixes weakness 2). curvature now has a crisp meaning
    (sharpness of the transfer corner, interpolating linear<->ReLU).
  * glans amplitude is fixed at 1 while shaft is scaled by L, so length controls
    the SHAPE (ridge-vs-bump balance), not just a redundant output scale
    (reduces weakness 1 for L).
  * Each unit is thus a tiny LEARNABLE per-node activation = a monotone ridge
    PLUS a localized bump. That is deliberately a hybrid of an MLP ridge unit and
    an RBF bump unit -- the central scientific question is whether that hybrid
    inductive bias ever beats a plain modern activation.

We still expect s, t to be partly redundant with W,b; the ablation study is
designed to measure exactly that rather than assume it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# softplus(0.5413) ~= 1.0  -> initialize positive params near unity.
_SP1 = 0.5413


class PhallicLayer(nn.Module):
    """Original v1 parody unit. Kept verbatim as a baseline to improve upon."""

    def __init__(self, in_features: int, out_features: int,
                 use: tuple[str, ...] = ("length", "girth", "curvature",
                                         "orientation", "sensitivity")):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.use = set(use)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.raw_length = nn.Parameter(torch.full((out_features,), _SP1))
        self.raw_girth = nn.Parameter(torch.full((out_features,), _SP1))
        self.curvature = nn.Parameter(torch.zeros(out_features))
        self.orientation = nn.Parameter(torch.zeros(out_features))
        self.raw_sensitivity = nn.Parameter(torch.full((out_features,), _SP1))
        self.base = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    # constrained params; when ablated, a feature is pinned to its neutral value
    @property
    def length(self):
        return F.softplus(self.raw_length) if "length" in self.use else torch.ones_like(self.raw_length)

    @property
    def girth(self):
        return F.softplus(self.raw_girth) + 1e-2 if "girth" in self.use else torch.ones_like(self.raw_girth)

    @property
    def sensitivity(self):
        return F.softplus(self.raw_sensitivity) + 1e-3 if "sensitivity" in self.use else torch.ones_like(self.raw_sensitivity)

    def forward(self, x):
        z = F.linear(x, self.weight, self.bias)
        L, G, s = self.length, self.girth, self.sensitivity
        k = self.curvature if "curvature" in self.use else torch.zeros_like(self.curvature)
        t = self.orientation if "orientation" in self.use else torch.zeros_like(self.orientation)
        u = s * z
        shaft = L * torch.tanh(u + k * u * torch.tanh(u))
        glans = L * torch.exp(-0.5 * ((u - t) / G) ** 2)
        return shaft + glans + self.base

    @torch.no_grad()
    def morphology(self):
        return {
            "length": self.length.detach().cpu(),
            "girth": self.girth.detach().cpu(),
            "curvature": self.curvature.detach().cpu(),
            "orientation": self.orientation.detach().cpu(),
            "sensitivity": self.sensitivity.detach().cpu(),
        }


class PhallicLayerV2(nn.Module):
    """Redesigned unit: non-saturating learnable ridge + localized bump.

    ``use`` selects which morphology features are active; an ablated feature is
    pinned to a neutral value so the unit degrades gracefully (used by the
    ablation study).
    """

    FEATURES = ("length", "girth", "curvature", "orientation", "sensitivity")

    def __init__(self, in_features: int, out_features: int,
                 use: tuple[str, ...] = FEATURES):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.use = set(use)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

        self.raw_length = nn.Parameter(torch.full((out_features,), _SP1))       # L>0
        self.raw_girth = nn.Parameter(torch.full((out_features,), _SP1))        # G>0
        self.raw_curvature = nn.Parameter(torch.full((out_features,), _SP1))    # c>0
        self.orientation = nn.Parameter(torch.zeros(out_features))              # t free
        self.raw_sensitivity = nn.Parameter(torch.full((out_features,), _SP1))  # s>0
        self.base = nn.Parameter(torch.zeros(out_features))

    def _pos(self, raw, name, floor=1e-3, neutral=1.0):
        if name in self.use:
            return F.softplus(raw) + floor
        return torch.full_like(raw, neutral)

    @property
    def length(self):
        return self._pos(self.raw_length, "length")

    @property
    def girth(self):
        return self._pos(self.raw_girth, "girth", floor=1e-2)

    @property
    def curvature(self):
        # neutral curvature = 1.0 (a fixed moderate knee) when ablated
        return self._pos(self.raw_curvature, "curvature")

    @property
    def sensitivity(self):
        return self._pos(self.raw_sensitivity, "sensitivity")

    @property
    def orient(self):
        return self.orientation if "orientation" in self.use else torch.zeros_like(self.orientation)

    def forward(self, x):
        z = F.linear(x, self.weight, self.bias)
        u = self.sensitivity * z
        # shaft: SiLU with a learnable knee sharpness (curvature)
        shaft = self.length * u * torch.sigmoid(self.curvature * u)
        # glans: unit-amplitude localized receptive field
        glans = torch.exp(-0.5 * ((u - self.orient) / self.girth) ** 2)
        return shaft + glans + self.base

    @torch.no_grad()
    def morphology(self):
        return {
            "length": self.length.detach().cpu(),
            "girth": self.girth.detach().cpu(),
            "curvature": self.curvature.detach().cpu(),
            "orientation": self.orient.detach().cpu(),
            "sensitivity": self.sensitivity.detach().cpu(),
        }


LAYERS = {"v1": PhallicLayer, "v2": PhallicLayerV2}
