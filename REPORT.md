# Phallic Neural Networks: An Honest Benchmark Report

**Question.** A PNN replaces the standard `Linear → activation` neuron with a
unit carrying five learnable *morphology* parameters (length, girth, curvature,
orientation, sensitivity). Does that morphology buy any measurable advantage
over a plain MLP with a modern activation?

**Short answer.** No. Across 9 datasets, 4 model scales, and a full
leave-one-out ablation, the morphology parameters provide **no statistically
meaningful accuracy benefit**, cost **~2× training time** and extra parameters,
and **stay pinned near their initialization** during training. The redesigned v2
unit fixes v1's gradient pathologies and is the better of the two PNNs, but
neither beats a SiLU/GELU MLP — and both fall slightly *behind* it as
dimensionality and scale grow.

This report documents how we got there, because the negative result is the
result.

---

## 1. Method

* **Models compared.** PNN-v1 (original parody unit), PNN-v2 (redesigned unit),
  and MLPs with ReLU / GELU / SiLU / Tanh. Plus a **parameter-matched** GELU-MLP
  (`mlp_gelu_pm`) widened to PNN-v2's parameter count.
* **Fair training.** One shared loop (`pnn/engine.py`): identical optimizer
  (Adam), LR, weight decay, epochs, batch size, seeds, and standardization for
  every model. Weight decay is applied only to linear weights (never to biases
  or morphology scalars) so no model is unfairly regularized.
* **Reporting.** Best test accuracy across training, mean ± std over seeds
  (5 seeds for small/tabular, 3 for image). Two hidden layers throughout.
* **Datasets.** small: XOR, two-moons, circles, spirals · tabular: breast-cancer,
  wine, digits · image: MNIST, Fashion-MNIST (10k train / 2k test subset, via
  OpenML).
* **Hardware.** RTX 4090; PyTorch 2.10 + CUDA.

> Honesty caveat: image runs use a 10k subset and ≤30 epochs, and the largest
> scaling point is ~1.2M params. Conclusions are robust within this budget;
> they are *not* claims about ImageNet-scale behavior.

---

## 2. Main benchmark (width-matched, best test acc, mean ± std)

| dataset        | PNN-v2 | PNN-v1 | MLP-relu | MLP-gelu | MLP-silu | MLP-tanh | MLP-gelu(pm) |
|----------------|:------:|:------:|:--------:|:--------:|:--------:|:--------:|:------------:|
| xor            | .9316  | .9328  | .9292 | .9304 | .9300 | .9296 | .9304 |
| two_moons      | .9664  | .9668  | .9664 | .9656 | .9656 | .9664 | .9664 |
| circles        | .9860  | .9860  | .9856 | .9840 | .9844 | .9856 | .9848 |
| spirals        | .6400  | .6380  | **.6488** | .6408 | .6360 | .6320 | .6452 |
| breast_cancer  | .9762  | .9748  | .9734 | .9734 | .9748 | .9762 | **.9776** |
| wine           | .9956  | 1.000  | 1.000 | .9956 | .9911 | .9956 | 1.000 |
| digits         | .9707  | .9809  | .9751 | .9738 | .9747 | **.9778** | .9773 |
| mnist          | .9558  | .9543  | .9560 | .9583 | **.9603** | .9505 | .9602 |
| fashion_mnist  | .8692  | .8658  | **.8707** | .8695 | .8705 | .8675 | .8697 |

Typical std is 0.002–0.013 (see `outputs/results.json`). Reading the table
against that noise floor:

* **Small / low-dim (xor, moons, circles):** all seven models tie. Nothing
  distinguishes a phallic neuron from a tanh neuron here.
* **Tabular:** ties within noise on breast-cancer/wine; on **digits PNN-v2 is the
  *weakest* model (.9707)** while a Tanh-MLP leads.
* **Image (high-dim):** PNN-v2 loses to **SiLU on MNIST by 0.45%** (≈3× the std)
  and trails the best MLP on Fashion. The advantage of modern non-saturating
  activations shows up exactly where theory predicts (higher dimension).
* **v2 vs v1:** v2 ≥ v1 on the image sets (the redesign helped); v1's occasional
  spikes (digits) are task-specific regularization from saturation, not a
  reproducible win — it collapses on MNIST/Fashion.

**Cost side of the ledger:** PNN carries ~31% more params than the width-matched
MLP on small tasks (1602 vs 1218) — shrinking to ~1.3% at image scale (119,818
vs 118,282), exactly the *amortization* effect (morphology is O(width), weights
are O(width·fan-in)). PNN trains ~**2× slower** per run everywhere.

![benchmark](outputs/benchmark_bars.png)

---

## 3. Scaling (best test acc vs parameter count)

![scaling](outputs/scaling_curves.png)

| params | digits PNN-v2 | digits MLP-gelu | fashion PNN-v2 | fashion MLP-silu |
|-------:|:-------------:|:---------------:|:--------------:|:----------------:|
| ~1–13k | 0.922 / 0.856 | 0.928 / 0.856   | 0.856          | 0.860            |
| ~40k   | 0.963         | 0.961           | 0.867          | 0.872            |
| ~120k  | 0.968         | 0.968           | 0.869          | 0.871            |
| ~190k–360k | 0.968     | **0.975**       | 0.866          | **0.874**        |
| ~1.2M  | 0.972         | **0.976**       | 0.866          | 0.869            |

The curves overlap at small scale and **diverge in the MLP's favor** as size
grows. PNN shows **no scaling advantage at any budget**; on Fashion it plateaus
*below* the MLPs. There is no regime in this sweep where morphology pays off.

---

## 4. Ablation — which morphology feature matters? (Δacc vs full PNN-v2)

![ablation](outputs/ablation_heatmap.png)

| dataset       | −length | −girth | −curvature | −orientation | −sensitivity | **all_off** |
|---------------|:-------:|:------:|:----------:|:------------:|:------------:|:-----------:|
| xor           | −0.04   | −0.08  | −0.08      | +0.00        | −0.04        | −0.32 |
| spirals       | +0.20   | **−0.92** | −0.36   | +0.32        | −0.40        | **−1.08** |
| circles       | +0.00   | +0.00  | +0.00      | +0.04        | +0.04        | +0.04 |
| digits        | +0.04   | −0.04  | −0.04      | −0.04        | +0.13        | **+0.22** |
| fashion_mnist | −0.13   | +0.02  | −0.08      | −0.08        | +0.05        | **+0.13** |

(values are percentage-point changes; std ≈ 0.1–0.4 pp)

* **Every single-feature deletion is within noise of zero** on every dataset
  except spirals.
* The **only** component with a real signal is **girth** — the Gaussian
  receptive field — and only on **spirals** (−0.92 pp), the one task with curved
  1-D manifolds where an RBF-style bump genuinely helps.
* **orientation contributes ≈ nothing** anywhere, confirming the predicted
  redundancy with the linear bias.
* On digits and Fashion, **turning *all* morphology off is *better*** (+0.22,
  +0.13 pp): the extra parameters are, at best, dead weight and, at worst, a mild
  optimization burden.

---

## 5. Why the morphology doesn't engage (diversity diagnostics)

`outputs/diversity.json`, coefficient of variation (CV = std/|mean|) of each
feature across all neurons after training:

| feature      | spirals CV | fashion CV | interpretation |
|--------------|:----------:|:----------:|----------------|
| length       | 0.09       | 0.05       | stays ≈ init (1.0) |
| girth        | 0.19       | 0.09       | mild spread |
| curvature    | 0.18       | 0.06       | stays ≈ init |
| sensitivity  | 0.12       | 0.05       | stays ≈ init |
| orientation  | 1.42       | 14.7       | scatters around 0 (≈ noise) |

Effective morphology dimensionality (participation ratio, max 5): **2.25**
(spirals), **2.90** (fashion). The parameter-evolution plot shows the same thing
visually — every knob barely leaves its starting value:

![evolution](outputs/param_evolution_spirals.png)

The optimizer simply does not find the morphology degrees of freedom useful, so
it leaves them near initialization. That is the mechanistic reason the ablations
are flat.

---

## 6. What *is* a PNN, mechanistically?

The v2 unit is `shaft(u) = L·u·σ(c·u)` (a SiLU with learnable knee) plus
`glans(u) = exp(−½((u−t)/G)²)` (a unit RBF bump), with `u = s·(Wx+b)`. So each
neuron is a **ridge unit + a localized bump** — a literal hybrid:

* **Like an MLP** in that the dominant, load-bearing term is the monotone ridge
  (`shaft`); ablating everything *but* the ridge changes almost nothing.
* **Like an RBF network** in the `glans` bump — and this is the only part with
  any measured effect (spirals/girth).
* **Like a KAN / learnable-activation net** in spirit (per-node parameterized
  activation), but far more rigid: a KAN learns a free-form spline per edge,
  whereas a PNN has 5 scalar shape knobs per node — too few to express anything
  the linear layer + a fixed modern activation can't already represent.
* **Not** meaningfully mixture-of-experts: there is no input-dependent routing;
  the "regions" sum unconditionally.

So a PNN behaves like **an MLP with a small, mostly-inert RBF correction.** It
sits between MLP and RBF, much closer to MLP.

---

## 7. Strengths, weaknesses, recommendation

**Strengths (honest):**
* It works — it is a valid universal approximator and trains stably.
* v2 fixed v1's saturation: non-saturating shaft → competitive at small scale.
* The `girth` bump is a real, if tiny, inductive bias for curved 1-D manifolds.

**Weaknesses (decisive):**
* No accuracy win over a SiLU/GELU MLP on any of 9 datasets; *losses* at higher
  dimension and larger scale.
* ~2× compute and extra parameters for that null result.
* 3 of 5 morphology knobs (length, orientation, sensitivity) are largely
  redundant with the linear map; ablations and CV diagnostics both confirm it.
* Parameters don't engage — they stay near initialization.

**Recommendation.** As a serious architecture, **do not use PNNs over a plain
GELU/SiLU MLP.** The morphology adds cost without benefit. If one wanted to
salvage the idea, the *only* component worth keeping is the per-neuron Gaussian
receptive field (girth) — i.e., investigate proper **RBF / RBF-MLP hybrids**,
which is well-trodden ground. As a teaching artifact for "custom differentiable
layers, fair benchmarking, and skeptical evaluation," it is excellent.

---

## 8. Future work (if pursued honestly)

* Give the receptive field **real expressive freedom** (multiple bumps per
  neuron, or a learned spline à la KAN) and re-test — the rigid 5-scalar
  parameterization is likely what starves the benefit.
* **Input-dependent** morphology (predict girth/orientation from the input) would
  turn the unit into an actual conditional/MoE mechanism, which the current
  static version is not.
* Test on tasks with known radial/periodic structure where RBF bias *should*
  help, to find the regime (if any) where PNNs beat MLPs honestly.

---

## 9. Reproduce

```bash
pip install -r requirements.txt
python experiments/run_benchmarks.py     # -> outputs/results.json  + bars
python experiments/run_scaling.py        # -> outputs/scaling.json
python experiments/run_ablation.py       # -> outputs/ablation.json
python experiments/make_visuals.py       # -> all PNGs + diversity.json
```

All randomness is seeded; numbers above were produced by these scripts on a
single RTX 4090.
