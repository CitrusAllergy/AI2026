"""Plot training curves, confusion matrices, and representative test errors."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from torchvision.datasets import CIFAR10

from dataset import DATA_DIR


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def plot_curves(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.65), layout="constrained")
    for run, label, color in zip(runs, ["Baseline", "Augmented"], ["#2563a6", "#b34b2d"]):
        rows = read_rows(run / "history.csv")
        epochs = [int(row["epoch"]) for row in rows]
        for ax, metric in zip(axes, ["loss", "accuracy"]):
            for split, style in [("train", "--"), ("val", "-")]:
                values = [float(row[f"{split}_{metric}"]) for row in rows]
                if metric == "accuracy":
                    values = [100 * value for value in values]
                ax.plot(epochs, values, style, color=color, marker="o", markersize=3,
                        label=f"{label} / {split}")
            ax.set(xlabel="Epoch", xticks=epochs)
            ax.grid(alpha=0.25)
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.savefig(out / "curves.png", dpi=200)
    plt.close(fig)


def plot_confusion(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
    for ax, label, run in zip(axes, ["Baseline", "Augmented"], runs):
        with (run / "confusion.csv").open(newline="", encoding="utf-8") as stream:
            classes, *rows = list(csv.reader(stream))
        counts = np.array([row[1:] for row in rows], dtype=int)
        matrix = ax.imshow(counts / counts.sum(axis=1, keepdims=True), vmin=0, vmax=1, cmap="Blues")
        for i, row in enumerate(counts):
            for j, value in enumerate(row):
                ax.text(j, i, value, ha="center", va="center", fontsize=6,
                        color="white" if value > 500 else "black")
        ax.set(title=label, xlabel="Predicted class", ylabel="True class",
               xticks=range(10), yticks=range(10), xticklabels=classes[1:], yticklabels=classes[1:])
        ax.tick_params(axis="x", rotation=60, labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
    fig.colorbar(matrix, ax=axes, shrink=0.75, label="Share of true class")
    fig.savefig(out / "confusion.png", dpi=210)
    plt.close(fig)


def plot_mistakes(run, out):
    from collections import Counter

    mistakes = read_rows(run / "mistakes.csv")
    pairs = Counter((row["true"], row["prediction"]) for row in mistakes)
    data = CIFAR10(DATA_DIR, train=False, download=False)
    sample_rows = []
    for pair, _ in pairs.most_common(3):
        group = [row for row in mistakes if (row["true"], row["prediction"]) == pair]
        sample_rows.extend(sorted(group, key=lambda row: -float(row["confidence"]))[:2])
    with (out / "error_examples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["test_index", "true", "prediction", "confidence"])
        writer.writeheader()
        writer.writerows(sample_rows)
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.7), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, row in zip(axes.flat, sample_rows):
        index = int(row["test_index"])
        ax.imshow(data[index][0], interpolation="nearest")
        ax.set_title(f"#{index}  {row['true']} → {row['prediction']}\n"
                     f"Predicted probability: {float(row['confidence']):.1%}", fontsize=8)
    fig.savefig(out / "error_examples.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("augmented", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [args.baseline, args.augmented]
    plot_curves(runs, args.out)
    plot_confusion(runs, args.out)
    plot_mistakes(args.augmented, args.out)


if __name__ == "__main__":
    main()
