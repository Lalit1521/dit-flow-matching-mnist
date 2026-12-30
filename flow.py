"""Flow matching on MNIST: data loading, training loss and CFG Euler sampling.

Linear Gaussian path:  x_t = t * z + (1 - t) * eps,  t in [0, 1]
Target vector field:   u_t(x | z) = (z - x_t) / (1 - t) = z - eps
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

MNIST_MEAN, MNIST_STD = 0.1305, 0.2891
NULL_LABEL = 10  # extra class used for classifier-free guidance


def load_mnist(root: str, device: torch.device) -> tuple:
    """Whole MNIST train set as normalised (60000, 1, 32, 32) images + labels, kept on `device`."""
    ds = datasets.MNIST(root=root, train=True, download=True)
    x = ds.data.float().div(255).unsqueeze(1).to(device)
    x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
    x = (x - MNIST_MEAN) / MNIST_STD
    return x, ds.targets.to(device)


def flow_matching_loss(model: nn.Module, z: torch.Tensor, y: torch.Tensor,
                       cfg_drop: float, t_eps: float = 1e-3) -> torch.Tensor:
    """MSE between predicted and conditional vector field, with random label dropout for CFG."""
    b = z.shape[0]
    y = torch.where(torch.rand(b, device=z.device) < cfg_drop, torch.full_like(y, NULL_LABEL), y)
    t = torch.rand(b, device=z.device) * (1 - t_eps) + t_eps
    eps = torch.randn_like(z)
    tt = t.view(-1, 1, 1, 1)
    x_t = tt * z + (1 - tt) * eps
    return F.mse_loss(model(x_t, t, y), z - eps)


@torch.no_grad()
def sample(model: nn.Module, labels: torch.Tensor, guidance: float = 3.0,
           num_steps: int = 100, img_shape=(1, 32, 32)) -> torch.Tensor:
    """Integrate the CFG vector field from noise (t=0) to data (t=1) with Euler steps.

    Guided field: (1 - w) * u(x, t, null) + w * u(x, t, y).
    Returns images in [0, 1].
    """
    device = labels.device
    b = labels.shape[0]
    x = torch.randn(b, *img_shape, device=device)
    null = torch.full_like(labels, NULL_LABEL)
    ts = torch.linspace(0, 1, num_steps + 1, device=device)
    for i in range(num_steps):
        t = ts[i].expand(b)
        u = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([labels, null]))
        u_cond, u_uncond = u.chunk(2)
        x = x + ((1 - guidance) * u_uncond + guidance * u_cond) * (ts[i + 1] - ts[i])
    return (x * MNIST_STD + MNIST_MEAN).clamp(0, 1)
