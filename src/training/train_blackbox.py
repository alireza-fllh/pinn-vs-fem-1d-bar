"""
Command-line interface: train the black-box MLP on a supervised dataset.

Author: Alireza Fallahnejad
"""

from __future__ import annotations

import argparse

from src.core import BBConfig, train_bb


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
