# Phallic Neural Networks (PNN)

A morphology-parameterized neuron — and an **honest, skeptical evaluation** of
whether that morphology actually helps.

> Started as a parody paper (*Journal of Computational Phallodynamics*, Vol. 69).
> Became a real, reproducible study. The joke names stayed; the math and the
> benchmarking are serious. **Spoiler: the morphology gives no measurable
> advantage over a plain GELU/SiLU MLP.** See [`REPORT.md`](REPORT.md).

![architecture](outputs/architecture.png)

## The idea

Each neuron applies a per-unit, geometrically parameterized activation on top of
a standard linear projection `z = Wx + b`. With `u = s·z`:

```
shaft(u) = L · u · σ(c · u)              # SiLU ridge with a learnable knee
glans(u) = exp(-0.5 · ((u - t)/G)^2)     # localized Gaussian receptive field
y        = shaft(u) + glans(u) + base
```

| name        | symbol | role                                                |
|-------------|--------|-----------------------------------------------------|
| length      | `L`    | shaft (ridge) transport gain                        |
| girth       | `G`    | width of the Gaussian receptive field               |
| curvature   | `c`    | knee sharpness of the ridge (linear ↔ ReLU)         |
| orientation | `t`    | center of the receptive field                       |
| sensitivity | `s`    | input gain                                          |

So a PNN unit is a **monotone ridge + a localized bump** — deliberately a hybrid
of an MLP unit and an RBF unit. The research question is whether that hybrid bias
ever beats a modern activation. ([Two layer designs are included](pnn/layers.py):
`v1` is the original saturating parody unit; `v2` is the redesigned one above.)

## TL;DR results

| | finding |
|---|---|
| **Accuracy** | Tied with MLPs on small/low-dim tasks; **loses** to SiLU/GELU at higher dimension (MNIST, Fashion) and at larger scale. |
| **Cost** | ~2× training time; extra parameters. |
| **Ablation** | Every morphology feature is within noise of zero contribution; only `girth` helps, and only on spirals. On MNIST/Fashion, turning **all** morphology off is as good or better. |
| **Diagnostics** | Morphology params stay pinned near their initialization — the optimizer never finds them useful. |
| **Verdict** | Use a GELU/SiLU MLP. PNNs are a great teaching artifact, not a better architecture. |

Full tables, plots, and analysis: **[`REPORT.md`](REPORT.md)**.

## Install

```bash
git clone <repo-url> && cd phallic-neural-networks
pip install -r requirements.txt
```

Requires Python ≥ 3.10, PyTorch, scikit-learn, matplotlib, numpy. MNIST /
Fashion-MNIST are fetched once from OpenML and cached under `data/`.

## Quickstart

```python
import torch
from pnn import build_model, DATASETS
from pnn.engine import train_once

tr, te = DATASETS["two_moons"](seed=0, device="cuda")
model = build_model("pnn_v2", in_f=2, hidden=[32, 32], n_cls=2).to("cuda")
out = train_once(model, tr, te, epochs=300, device="cuda")
print("best test acc:", out["best_acc"])
```

See [`notebooks/quickstart.ipynb`](notebooks/quickstart.ipynb) for a guided tour.

## Reproduce the whole study

```bash
python experiments/run_benchmarks.py   # 9 datasets × 7 models, multi-seed
python experiments/run_scaling.py      # 1k → 1.2M params
python experiments/run_ablation.py     # leave-one-morphology-out
python experiments/make_visuals.py     # morphology + summary plots
python experiments/make_diagram.py     # architecture figure
```

Outputs (JSON results + PNG plots) land in `outputs/`.

## Layout

```
pnn/
  layers.py      PhallicLayer (v1) + PhallicLayerV2  — core math + analysis
  models.py      PhallicNet, configurable-activation MLP, param matching
  data.py        synthetic / tabular / image datasets (cached)
  engine.py      one shared, fair training loop
  metrics.py     morphology diversity + effective dimensionality
  morphology.py  capsule viz, parameter evolution, sensitivity plots
experiments/     run_benchmarks / run_scaling / run_ablation / make_visuals / make_diagram
notebooks/       quickstart.ipynb
REPORT.md        the honest benchmark report
```

## License

MIT. The science is free; the puns are priceless.
