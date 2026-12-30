"""Diffusion Transformer (DiT) vector-field model.

Module and parameter names match DiT_transformer.ipynb, so a state_dict from the
notebook loads into DiffusionTransformerFlowModel here.
"""
from typing import List, Type

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, dims: List[int], activation: Type[nn.Module] = nn.SiLU, final_init: bool = False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(activation())
        self.net = nn.Sequential(*layers)
        if final_init:  # zero-init last layer (adaLN-Zero)
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourierEncoder(nn.Module):
    """Time embedding t (b,) -> (b, dim) with learnable random frequencies."""

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.weights = nn.Parameter(torch.randn(1, dim // 2))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        f = 2 * torch.pi * self.weights * t.unsqueeze(1)  # b, dim/2
        return torch.cat([torch.cos(f), torch.sin(f)], dim=1)


class Patchifier(nn.Module):
    """(b, c, H, W) -> (b, N, dim) with a strided convolution."""

    def __init__(self, img_size: int, patch_size: int, c_in: int, dim: int):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.proj = nn.Conv2d(c_in, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class MHA(nn.Module):
    """Multi-head self-attention."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.d_head = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.d_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # b, h, n, hd
        attn = F.softmax(q @ k.transpose(-2, -1) * self.d_head ** -0.5, dim=-1)  # b, h, n, n
        out = (attn @ v).permute(0, 2, 1, 3).reshape(b, n, d)
        return self.out(out)


class DiffusionTransformerLayer(nn.Module):
    """Transformer block with adaLN-Zero conditioning (scale, shift, gate)."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.condition_mlp = MLP([dim, 4 * dim, 6 * dim], final_init=True)
        self.attn = MHA(dim, heads)
        self.ffwd = MLP([dim, 4 * dim, dim])

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g1, b1, a1, g2, b2, a2 = self.condition_mlp(c).unsqueeze(1).chunk(6, dim=-1)
        x = x + a1 * self.attn(self.ln1(x) * (1 + g1) + b1)
        x = x + a2 * self.ffwd(self.ln2(x) * (1 + g2) + b2)
        return x


class DiffusionTransformer(nn.Module):
    def __init__(self, depth: int, n_tokens: int, dim: int, heads: int):
        super().__init__()
        self.positional_embeddings = nn.Embedding(n_tokens, dim)
        self.blocks = nn.ModuleList([DiffusionTransformerLayer(dim, heads) for _ in range(depth)])

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        x = x + self.positional_embeddings(torch.arange(x.shape[1], device=x.device))
        for block in self.blocks:
            x = block(x, c)
        return x


class Depatchifier(nn.Module):
    """(b, N, dim) -> (b, c_out, H, W): RMSNorm -> MLP -> unpatch -> 3x3 conv."""

    def __init__(self, img_size: int, patch_size: int, dim: int, final_dim: int, c_out: int):
        super().__init__()
        assert img_size % patch_size == 0, "Image size must be divisible by patch size"
        self.img_size = img_size
        self.patch_size = patch_size
        self.final_dim = final_dim
        self.ln1 = nn.RMSNorm(dim)
        self.mlp = MLP([dim, 4 * dim, final_dim * patch_size ** 2])
        self.conv = nn.Conv2d(final_dim, c_out, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        p, f = self.patch_size, self.final_dim
        h = w = self.img_size // p
        x = self.mlp(self.ln1(x))                      # b, n, f*p*p
        x = x.view(b, h, w, f, p, p).permute(0, 3, 1, 4, 2, 5)
        x = x.reshape(b, f, self.img_size, self.img_size)
        return self.conv(x)


class DiffusionTransformerFlowModel(nn.Module):
    """u_theta(x, t, y): predicts the flow-matching vector field."""

    def __init__(self, img_size: int = 32, patch_size: int = 4, num_layers: int = 8, c: int = 1,
                 dim: int = 256, heads: int = 8, final_dim: int = 10, n_classes: int = 11):
        super().__init__()
        self.time_embedder = FourierEncoder(dim)
        self.y_embedder = nn.Embedding(n_classes, dim)
        self.patchifier = Patchifier(img_size, patch_size, c, dim)
        self.dit = DiffusionTransformer(num_layers, (img_size // patch_size) ** 2, dim, heads)
        self.depatchifier = Depatchifier(img_size, patch_size, dim, final_dim, c)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """x: (b, c, H, W), t: (b,), y: (b,) int labels -> (b, c, H, W)"""
        c = self.time_embedder(t) + self.y_embedder(y)
        return self.depatchifier(self.dit(self.patchifier(x), c))
