# Diffusion Transformer (DiT) with Flow Matching — from scratch

A class-conditional **Diffusion Transformer (DiT)** built from scratch in PyTorch and trained from scratch on MNIST using **flow matching** with **classifier-free guidance (CFG)**.

The project comes in two forms:

- **Python scripts** (`train.py`, `sample.py`) that train the model, save the weights and generate digits from the command line.
- **A notebook** ([`DiT_transformer.ipynb`](DiT_transformer.ipynb)) that builds everything up step by step: the probability path, the ODE/SDE simulators, a 2-D toy experiment, and then the transformer.

No pretrained weights and no `diffusers` or `timm` components are used.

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
| Precision | bf16 autocast on CUDA (`train.py`) |
| Batch size | 256 |
| Training steps | 20,000 (checkpoint every 1,000) |
| CFG label-drop prob. | 0.35 |

---

## Repository layout

```
├── model.py              # DiT: Fourier time embedding, patchifier, MHA, adaLN-Zero blocks, depatchifier
├── flow.py               # MNIST loading, flow-matching loss, CFG Euler sampler
├── train.py              # training script → checkpoints/*.pt
├── sample.py             # inference script → samples.png
├── DiT_transformer.ipynb # step-by-step notebook (toy 2-D experiment + DiT on MNIST)
└── requirements.txt
```

The modules and parameter names in `model.py` match the notebook, so weights trained in the notebook load into the scripts.

---

## Getting started

```bash
git clone <this-repo-url>
cd <repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

MNIST is downloaded to `./data` the first time you train.

### 1. Train (generate the weights)

```bash
python train.py                      # defaults = configuration in the table above
python train.py --steps 5000         # shorter run
python train.py --help               # all options (model size, lr, batch size, CFG drop, ...)
```

The run writes these files to `checkpoints/`:

| File | Contents |
|---|---|
| `dit_mnist.pt` | final weights + model config (used by `sample.py`) |
| `dit_stepXXXXXX.pt` | intermediate checkpoint every `--ckpt-every` steps (default 1,000; ~82 MB each) |
| `samples_stepXXXXXX.png` | preview grid (8 per digit, guidance 3) at each checkpoint |
| `loss.png` | training-loss curve |

On a 4 GB RTX A1000 laptop GPU, training runs at about 4.8 steps/s with the default settings, so the full 20k steps take about 70 minutes.

### 2. Inference (generate digits)

```bash
python sample.py --ckpt checkpoints/dit_mnist.pt                          # 8 of each digit → samples.png
python sample.py --digits 3 7 --n 16 --guidance 5 --out sevens_threes.png
python sample.py --guidance 1.0                                           # no guidance
```

| Option | Meaning | Default |
|---|---|---|
| `--digits` | which digits to generate | 0–9 |
| `--n` | samples per digit (one row per digit) | 8 |
| `--guidance` | CFG scale `w` | 3.0 |
| `--steps` | Euler integration steps | 100 |

### 3. Notebook

To follow the derivation step by step, run [`DiT_transformer.ipynb`](DiT_transformer.ipynb) from top to bottom. The notebook writes its checkpoints and sample grids to `runs/<random-run-name>/`.

### Notes on the scripts

- With the linear schedule, the target vector field `(z − x_t)/(1 − t)` simplifies to `z − ε`. `flow.py` regresses on `z − ε` directly, which is numerically safer near `t = 1`.
- At sampling time, the conditional and unconditional CFG predictions are computed in a single batched forward pass.

---

## Requirements

Python 3.10+ and PyTorch ≥ 2.5 (the code uses `nn.Buffer` and `nn.RMSNorm`). A CUDA GPU is strongly recommended. See [`requirements.txt`](requirements.txt).
