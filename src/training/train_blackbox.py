"""
Black-box neural network training for supervised learning.

Implements data-driven neural networks that learn input-output mappings
without physics constraints, serving as baseline comparison for PINNs.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class BBNet(nn.Module):
    """
    Black-box neural network for supervised displacement prediction.

    Standard feedforward network with ReLU activations that learns to map
    [x_coordinate, parameter] inputs to displacement outputs.

    Args:
        in_dim: Input dimension (typically 2 for [x, P])
        out_dim: Output dimension (typically 1 for displacement)
        width: Hidden layer width
        depth: Number of hidden layers
    """
    def __init__(self, in_dim=2, out_dim=1, width=64, depth=4):
        super().__init__()
        layers = [nn.Linear(in_dim, width), nn.ReLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.ReLU()]
        layers += [nn.Linear(width, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass ensuring proper input shape."""
        if x.ndim == 1: x = x.unsqueeze(1)
        return self.net(x)


@dataclass
class BBConfig:
    """
    Configuration for black-box neural network training.

    Args:
        lr: Learning rate for Adam optimizer
        epochs: Number of passes over the (shuffled) training set
        batch: Mini-batch size
        width: Network width (hidden layer size)
        depth: Network depth (number of hidden layers)
        seed: Random seed for reproducibility
        snap_every: Frequency of prediction snapshots (epochs)
        p_eval: Parameter value for evaluation snapshots
    """
    lr: float = 1e-3
    epochs: int = 6000
    batch: int = 256
    width: int = 64
    depth: int = 4
    seed: int = 0
    snap_every: int = 5
    p_eval: float = 0.6  # P used for visualization snapshots

def save_bb(model: BBNet, path) -> None:
    """Save weights together with the architecture needed to rebuild the network."""
    width = model.net[0].out_features
    depth = sum(isinstance(m, nn.Linear) for m in model.net) - 1
    torch.save({"width": width, "depth": depth, "state_dict": model.state_dict()}, path)


def load_bb(path) -> BBNet:
    """Rebuild a black-box network saved by `save_bb`, in eval mode."""
    ckpt = torch.load(path, map_location="cpu")
    model = BBNet(in_dim=2, width=ckpt["width"], depth=ckpt["depth"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def train_bb(npz_path, cfg: BBConfig, out_model, out_log) -> BBNet:
    """
    Train the black-box network on a supervised dataset with MSE loss.

    Each epoch is one pass over the shuffled dataset in mini-batches; the logged loss is
    the epoch mean. Predictions at P = cfg.p_eval are snapshotted every cfg.snap_every epochs.

    Args:
        npz_path: Dataset with X = [x, P] of shape (n, 2) and Y = u of shape (n, 1)
        cfg: Training configuration
        out_model: Checkpoint path (see `save_bb`)
        out_log: Training log path (losses, loss_names, snapshots)

    Returns:
        The trained network.
    """
    torch.manual_seed(cfg.seed)
    data = np.load(npz_path)
    X = torch.tensor(data["X"], dtype=torch.float32)  # [x, P]
    Y = torch.tensor(data["Y"], dtype=torch.float32)  # u (noisy)

    model = BBNet(in_dim=2, width=cfg.width, depth=cfg.depth)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    # Snapshot setup (prediction on a fixed x grid for P=cfg.p_eval)
    x_plot = torch.linspace(0, 1, 401).reshape(-1, 1)
    X_plot = torch.cat([x_plot, torch.full_like(x_plot, cfg.p_eval)], dim=1)

    losses, snaps, snap_epochs = [], [], []
    for ep in range(cfg.epochs):
        epoch_loss = 0.0
        for idx in torch.randperm(len(X)).split(cfg.batch):
            loss = loss_fn(model(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            epoch_loss += loss.item() * len(idx)
        losses.append(epoch_loss / len(X))

        if (ep + 1) % cfg.snap_every == 0:
            with torch.no_grad():
                snaps.append(model(X_plot).numpy().squeeze())
            snap_epochs.append(ep + 1)
        if (ep + 1) % 1000 == 0:
            print(f"[BB] epoch {ep+1}: loss={losses[-1]:.3e}")

    Path(out_model).parent.mkdir(parents=True, exist_ok=True)
    save_bb(model, out_model)
    print(f"[BB] Saved model to {out_model}")

    total = np.array(losses, dtype=np.float32)
    np.savez(out_log,
             losses=np.c_[total, total],               # total = data loss for a black box
             loss_names=np.array(["total", "data"]),
             x=x_plot.numpy().squeeze(),
             P=float(cfg.p_eval),
             snaps=np.stack(snaps) if snaps else np.zeros((0, len(x_plot))),
             snaps_epochs=np.array(snap_epochs, dtype=np.int32))
    print(f"[BB] Saved train log to {out_log}")
    return model


def main():
    """Command-line interface for black-box neural network training."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to dataset npz")
    d = BBConfig()  # one source of defaults for API and CLI
    ap.add_argument("--epochs", type=int, default=d.epochs)
    ap.add_argument("--batch", type=int, default=d.batch)
    ap.add_argument("--lr", type=float, default=d.lr)
    ap.add_argument("--width", type=int, default=d.width)
    ap.add_argument("--depth", type=int, default=d.depth)
    ap.add_argument("--p-eval", type=float, default=d.p_eval)
    ap.add_argument("--snap-every", type=int, default=d.snap_every)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--model-out", type=str, default="data/outputs/bb_model.pt")
    ap.add_argument("--log-out", type=str, default="data/outputs/bb_trainlog.npz")
    args = ap.parse_args()

    cfg = BBConfig(lr=args.lr, epochs=args.epochs, batch=args.batch,
                   width=args.width, depth=args.depth, seed=args.seed,
                   p_eval=args.p_eval, snap_every=args.snap_every)
    train_bb(args.data, cfg, args.model_out, args.log_out)

if __name__ == "__main__":
    main()
