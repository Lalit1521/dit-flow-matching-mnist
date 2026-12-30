# Diffusion Transformer (DiT) with Flow Matching — from scratch

A class-conditional **Diffusion Transformer (DiT)** built from scratch in PyTorch and trained from scratch on MNIST using **flow matching** with **classifier-free guidance (CFG)**.

Everything lives in a single notebook: [`DiT_transformer.ipynb`](DiT_transformer.ipynb). It contains the probability path, the ODE/SDE simulators, the training loop and the transformer itself (attention, adaLN-style conditioning, patchify and unpatchify). It uses no pretrained weights and no `diffusers` or `timm` components.

---

## Highlights

- **Flow matching** on a Gaussian conditional probability path with a linear schedule (α<sub>t</sub> = t, β<sub>t</sub> = 1 − t).
- **Classifier-free guidance**: labels are randomly dropped to a null class during training, and the conditional and unconditional fields are blended at sampling time.
- **DiT architecture written by hand**:
  - convolutional patch embedding,
  - multi-head self-attention implemented from scratch (no `nn.MultiheadAttention`),
  - adaLN-Zero-style conditioning (scale, shift and gate, zero-initialised),
  - an MLP + pixel-shuffle + conv depatchifier.
- **Euler ODE sampler** for generation (an Euler–Maruyama SDE sampler is also implemented).
- **2-D sanity check**: before scaling to images, CFG flow matching is tested with a small MLP on a 3-mode Gaussian mixture.

---

## Method

### Probability path

Data `z ~ p_data` is connected to noise `ε ~ N(0, I)` by

```
x_t = α_t · z + β_t · ε,      α_t = t,  β_t = 1 − t,   t ∈ [0, 1]
```

The model `u_θ(x, t, y)` regresses the **conditional vector field**

```
u_t(x | z) = (α̇_t − (β̇_t / β_t) · α_t) · z + (β̇_t / β_t) · x
```

with an MSE loss. `t` is sampled uniformly from `[ε, 1]` with `ε = 1e-3`, which avoids dividing by zero at `β_t = 0`.

### Classifier-free guidance

- **Training:** each label is replaced by a null class (`10` for MNIST) with probability `η = 0.35`.
- **Sampling:** the guided vector field is

```
ũ_t(x | y) = (1 − w) · u_θ(x, t, ∅) + w · u_θ(x, t, y)
```

  It is integrated from `t = 0` (noise) to `t ≈ 1` (data) with the Euler method. The default is 100 steps, and samples are shown for `w ∈ {1, 3, 5}`.

---

## Architecture

```
x (B,1,32,32) ──► Patchifier (Conv2d k=p, s=p) ──► tokens (B, N, D) + learned pos. emb.
                                                         │
t ──► Fourier features (learnable freqs) ─┐              ▼
                                          ├─ c = t_emb + y_emb ──► N × DiT block
y ──► nn.Embedding(11, D) ────────────────┘              │
                                                         ▼
                              Depatchifier: RMSNorm → MLP → unpatch → Conv3×3 ──► u_θ (B,1,32,32)
```

**DiT block** (adaLN-Zero style). `c` goes through an MLP whose last layer is zero-initialised and outputs 6 × D values (γ₁, β₁, α₁, γ₂, β₂, α₂):

```
x = x + α₁ · MHA( LN(x) · (1 + γ₁) + β₁ )
x = x + α₂ · FFN( LN(x) · (1 + γ₂) + β₂ )
```

Because the gates start at zero, every block begins as the identity, which keeps early training stable.

### MNIST configuration

| Setting | Value |
|---|---|
| Image size | 32 × 32 (MNIST resized), 1 channel, normalised |
| Patch size | 4 → 64 tokens |
| Hidden dim | 256 |
| Layers / heads | 8 / 8 |
| Classes | 10 digits + 1 null (CFG) |
| Parameters | ~21.5 M (≈ 82 MiB fp32) |
| Optimiser | AdamW, lr 4e-4, weight decay 1e-4, 500-step linear warm-up |
| Batch size | 256 |
| Training steps | 20,000 (checkpoint every 1,000) |
| CFG label-drop prob. | 0.35 |

---

## Notebook layout

| Section | Contents |
|---|---|
| Distributions | `Sampleable`, `IsotropicGaussian`, `GMM`, `MNISTSampler` |
| Probability paths | `ConditionalProbabilityPath`, `GaussianConditionalProbabilityPath`, `LinearAlpha`, `LinearBeta` |
| Dynamics & sampling | `ODE`, `SDE`, `EulerSimulator`, `EulerMaruyamaSimulator`, `CFGVectorFieldODE` |
| Training | `Trainer` (AdamW + warm-up + checkpointing), `CFGTrainer`, `MNISTCFGTrainer` |
| Toy experiment | `MLPConditionalVectorField` on a 3-mode 2-D GMM |
| DiT | `FourierEncoder`, `Patchifier`, `MHA`, `DiffusionTransformerLayer`, `DiffusionTransformer`, `Depatchifier`, `DiffusionTransformerFlowModel` |
| Visualisation | `visualize_output` for sample grids at several guidance scales |

---

## Getting started

```bash
git clone <this-repo-url>
cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook DiT_transformer.ipynb
```

Run the cells from top to bottom. MNIST is downloaded to `./data` automatically. Each training run writes checkpoints (`step_XXXXXX_model.pt`, `step_XXXXXX_opt.pt`) and sample grids (`step_XXXXXX_output.png`) to `runs/<random-run-name>/`.

A CUDA GPU is strongly recommended: the full 20k-step run is impractically slow on CPU.

---

## Requirements

Python 3.10+ and PyTorch ≥ 2.5 (the code uses `nn.Buffer` and `nn.RMSNorm`). See [`requirements.txt`](requirements.txt).
