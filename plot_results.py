"""
Plots the training-loss and accuracy curves of the CIFAR-10 runs (ZCA, 200 epochs) and prints the results table.
Curves = mean over seeds, shaded band = min..max over seeds. The csv files are written by train.py
(one row every --eval-every epochs: epoch 0, 4, 9, ..., 199).

    python plot_results.py --runs runs --out figures
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = (1, 2)
# label, csv name ({seed} is filled in), colour, error rate (%) reported in the paper
CONFIGS = [
    ("WN + mean-only BN", "wn_mobn_lr0p003_zca_s{seed}.csv", "#d62728", 7.31),
    ("BN", "bn_lr0p003_zca_s{seed}.csv", "#1f77b4", 8.05),
    ("WN", "wn_lr0p003_zca_s{seed}.csv", "#2ca02c", 8.46),
    ("Normal (fixed g, Glorot init, lr 1e-3)", "none_fixg_lr0p001_zca_glorot_s{seed}.csv", "#7f7f7f", 8.43),
]
KEYS = ("epoch", "train_loss", "train_acc", "test_acc")


def read(path):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in KEYS}


def load(runs_dir):
    data = {}
    for label, pattern, _, _ in CONFIGS:
        runs = []
        for seed in SEEDS:
            path = os.path.join(runs_dir, pattern.format(seed=seed))
            if os.path.exists(path):
                runs.append(read(path))
            else:
                print("missing:", path)
        if runs:
            n = min(len(r["epoch"]) for r in runs)
            data[label] = {k: np.stack([r[k][:n] for r in runs]) for k in KEYS}
    return data


def draw(ax, data, key, scale=1.0, first_epoch=0):
    for label, _, colour, _ in CONFIGS:
        if label not in data:
            continue
        d = data[label]
        m = d["epoch"][0] >= first_epoch
        x = d["epoch"][0][m] + 1                                  # 1-based epoch number
        y = d[key][:, m] * scale
        ax.plot(x, y.mean(0), color=colour, lw=1.8, label=label)
        ax.fill_between(x, y.min(0), y.max(0), color=colour, alpha=0.2, lw=0)
        # NEW: thin lines per seed
        for i in range(y.shape[0]):
            ax.plot(x, y[i], color=colour, lw=0.7, alpha=0.6, ls="--")
    ax.axvline(100, color="k", ls=":", lw=1)                      # lr decay + beta1 = 0.5 starts here
    ax.grid(alpha=0.3)
    ax.set_xlabel("epoch")


def zoom_limits(data, key, scale, epoch=100, pad=(0.3, 0.2), hi_cap=None):
    vals = []
    for d in data.values():
        m = d["epoch"][0] >= epoch
        vals.append(d[key][:, m] * scale)
    lo, hi = min(v.min() for v in vals) - pad[0], max(v.max() for v in vals) + pad[1]
    return lo, (min(hi, hi_cap) if hi_cap else hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="figures")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    data = load(args.runs)

    # 1) training loss
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    draw(ax, data, "train_loss")
    ax.set_yscale("log")
    ax.set_ylabel("training loss (cross-entropy, with noise + dropout)")
    ax.set_title("Training loss (mean of 2 seeds, band = min..max)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "train_loss.png"), dpi=150)

    # 2) test accuracy: full range + zoom on the lr-decay phase
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    draw(axes[0], data, "test_acc", 100)
    axes[0].set_ylim(30, 95)
    axes[0].set_ylabel("test accuracy (%)")
    axes[0].set_title("Test accuracy")
    axes[0].legend(loc="lower right")
    draw(axes[1], data, "test_acc", 100, first_epoch=100)
    axes[1].set_ylim(*zoom_limits(data, "test_acc", 100))
    axes[1].set_title("Test accuracy, epochs 101-200 (lr decay phase)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "test_accuracy.png"), dpi=150)

    # 3) training accuracy: full range + zoom
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    draw(axes[0], data, "train_acc", 100)
    axes[0].set_ylim(30, 101)
    axes[0].set_ylabel("training accuracy (%, with noise + dropout)")
    axes[0].set_title("Training accuracy")
    axes[0].legend(loc="lower right")
    draw(axes[1], data, "train_acc", 100, first_epoch=100)
    axes[1].set_ylim(*zoom_limits(data, "train_acc", 100, pad=(0.3, 0.1), hi_cap=100.05))
    axes[1].set_title("Training accuracy, epochs 101-200")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "train_accuracy.png"), dpi=150)

    # results table: test accuracy = mean of the last 5 evaluations (epochs 180, 185, ..., 200), then mean over seeds
    lines = ["| mode | " + " | ".join(f"seed {s}" for s in SEEDS) + " | mean acc. | mean error | paper error |",
             "|---|" + "---|" * (len(SEEDS) + 3)]
    for label, _, _, paper in CONFIGS:
        if label not in data:
            continue
        per_seed = (data[label]["test_acc"][:, -5:].mean(1) * 100)
        lines.append(f"| {label} | " + " | ".join(f"{v:.2f}%" for v in per_seed)
                     + f" | {per_seed.mean():.2f}% | {100 - per_seed.mean():.2f}% | {paper:.2f}% |")
    table = "\n".join(lines)
    print(table)
    open(os.path.join(args.out, "results_table.md"), "w").write(table + "\n")


if __name__ == "__main__":
    main()