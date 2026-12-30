"""Train the DiT flow-matching model on MNIST.

Example:
    python train.py --steps 20000 --batch-size 256 --out-dir checkpoints
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchvision.utils import save_image
from tqdm import tqdm

from flow import flow_matching_loss, load_mnist, sample
from model import DiffusionTransformerFlowModel


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # model
    p.add_argument("--patch-size", type=int, default=4)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--heads", type=int, default=8)
    # optimisation
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--cfg-drop", type=float, default=0.35, help="probability of replacing the label with the null class")
    # io
    p.add_argument("--ckpt-every", type=int, default=1000)
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    images, labels = load_mnist(args.data_dir, device)
    config = dict(img_size=32, patch_size=args.patch_size, num_layers=args.depth, c=1,
                  dim=args.dim, heads=args.heads, final_dim=10, n_classes=11)
    model = DiffusionTransformerFlowModel(**config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  params={n_params / 1e6:.2f}M  train images={len(images)}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    preview_labels = torch.arange(10, device=device).repeat_interleave(8)

    def save_checkpoint(step: int, name: str):
        torch.save({"model": model.state_dict(), "config": config, "step": step},
                   os.path.join(args.out_dir, name))
        model.eval()
        save_image(sample(model, preview_labels, guidance=3.0), os.path.join(args.out_dir, f"samples_step{step:06d}.png"), nrow=8)
        model.train()

    losses = []
    model.train()
    pbar = tqdm(range(1, args.steps + 1))
    for step in pbar:
        lr = args.lr * min(1.0, step / args.warmup) if args.warmup > 0 else args.lr
        for g in opt.param_groups:
            g["lr"] = lr

        idx = torch.randint(len(images), (args.batch_size,), device=device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = flow_matching_loss(model, images[idx], labels[idx], args.cfg_drop)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        losses.append(loss.item())
        pbar.set_description(f"step {step} lr={lr:.2e} loss={loss.item():.4f}")
        if args.ckpt_every and step % args.ckpt_every == 0:
            save_checkpoint(step, f"dit_step{step:06d}.pt")

    save_checkpoint(args.steps, "dit_mnist.pt")
    plt.plot(losses)
    plt.xlabel("step")
    plt.ylabel("loss")
    plt.yscale("log")
    plt.savefig(os.path.join(args.out_dir, "loss.png"), dpi=120)
    print(f"Saved final weights to {os.path.join(args.out_dir, 'dit_mnist.pt')}")


if __name__ == "__main__":
    main()
