"""Generate MNIST digits with a trained DiT checkpoint.

Examples:
    python sample.py --ckpt checkpoints/dit_mnist.pt                      # 8 of each digit
    python sample.py --ckpt checkpoints/dit_mnist.pt --digits 3 7 --n 16 --guidance 5
"""
import argparse

import torch
from torchvision.utils import save_image

from flow import sample
from model import DiffusionTransformerFlowModel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="checkpoints/dit_mnist.pt")
    p.add_argument("--digits", type=int, nargs="+", default=list(range(10)), help="digits to generate (0-9)")
    p.add_argument("--n", type=int, default=8, help="samples per digit")
    p.add_argument("--guidance", type=float, default=3.0, help="CFG scale w (1 = no guidance)")
    p.add_argument("--steps", type=int, default=100, help="Euler integration steps")
    p.add_argument("--out", default="samples.png")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    model = DiffusionTransformerFlowModel(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model"])

    labels = torch.tensor(args.digits, device=device).repeat_interleave(args.n)
    images = sample(model, labels, guidance=args.guidance, num_steps=args.steps)
    save_image(images, args.out, nrow=args.n)
    print(f"Saved {len(images)} samples (one row per digit) to {args.out}")


if __name__ == "__main__":
    main()
