"""Compare paired test outcomes and explain selected errors with Grad-CAM."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.functional import interpolate
from torchvision.datasets import CIFAR10

from dataset import DATA_DIR, image_transform
from model import BaselineCNN


def read_mistakes(path, size):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    indices = {int(row["test_index"]) for row in rows}
    if len(indices) != len(rows) or not all(0 <= index < size for index in indices):
        raise ValueError(f"Invalid or repeated test index in {path}")
    wrong = np.zeros(size, dtype=bool)
    wrong[list(indices)] = True
    return wrong


def compare_predictions(baseline, augmented, data):
    base_wrong = read_mistakes(baseline / "mistakes.csv", len(data))
    aug_wrong = read_mistakes(augmented / "mistakes.csv", len(data))
    # A positive difference means augmentation corrected a baseline error.
    delta = base_wrong.astype(int) - aug_wrong.astype(int)
    labels = np.asarray(data.targets)
    rng = np.random.default_rng(42)
    bootstrap = np.zeros(10000, dtype=int)
    for label in range(len(data.classes)):
        class_delta = delta[labels == label]
        counts = np.bincount(class_delta + 1, minlength=3)
        # Equivalent to resampling rows within each class with replacement.
        samples = rng.multinomial(len(class_delta), counts / len(class_delta), size=len(bootstrap))
        bootstrap += samples[:, 2] - samples[:, 0]
    return {
        "samples": len(data),
        "both_correct": int((~base_wrong & ~aug_wrong).sum()),
        "baseline_only": int((delta == -1).sum()),
        "augmented_only": int((delta == 1).sum()),
        "both_wrong": int((base_wrong & aug_wrong).sum()),
        "difference_pp": 100 * float(delta.mean()),
        "paired_bootstrap_95_pp": np.percentile(100 * bootstrap / len(data), [2.5, 97.5]).tolist(),
        "bootstrap_replicates": len(bootstrap),
        "bootstrap_seed": 42,
    }


def gradcam_forward(model, image):
    # Stop after the last ReLU, before the final spatial pooling layer.
    features = model.features[2][:-1](model.features[:2](image))
    scores = model.classifier(model.flatten(model.features[2][-1](features)))
    return features, scores


def gradcam_heatmap(scores, features, label, retain_graph=False):
    grad = torch.autograd.grad(scores[0, label], features, retain_graph=retain_graph)[0]
    weights = grad.mean(dim=(2, 3), keepdim=True)
    heat = (weights * features).sum(dim=1, keepdim=True).relu().detach()
    heat = interpolate(heat, size=(32, 32), mode="bilinear", align_corners=False)[0, 0]
    if not torch.isfinite(heat).all():
        raise ValueError("Non-finite Grad-CAM")
    return heat


def show_gradcam(run, examples, data, out):
    model = BaselineCNN()
    state = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()
    transform = image_transform()
    # Select the first (highest-confidence) image from each confusion pair
    # already reported in the error-example figure.
    with examples.open(encoding="utf-8", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    selected = {}
    for row in candidates:
        selected.setdefault((row["true"], row["prediction"]), row)
    if not selected:
        raise ValueError("The error example table must contain at least one sample")

    fig, axes = plt.subplots(len(selected), 3, squeeze=False, figsize=(6.8, 5.8),
                             layout="constrained")
    metrics = []
    for axs, row in zip(axes, selected.values()):
        index = int(row["test_index"])
        picture, target = data[index]
        image = transform(picture).unsqueeze(0)
        features, scores = gradcam_forward(model, image)
        predicted = int(scores.argmax(1).item())
        if (data.classes[target], data.classes[predicted]) != (row["true"], row["prediction"]):
            raise ValueError(f"Checkpoint prediction disagrees with logged error at {index}")
        probabilities = scores.detach().softmax(1)[0]
        axs[0].imshow(picture)
        axs[0].set_title(f"#{index}  {row['true']} → {row['prediction']}", fontsize=9)
        record = {"test_index": index, "true": row["true"], "prediction": row["prediction"],
                  "p_true": float(probabilities[target]), "p_predicted": float(probabilities[predicted])}
        for ax, label, kind in zip(axs[1:], (predicted, target), ("predicted", "true")):
            heat = gradcam_heatmap(scores, features, label, retain_graph=kind == "predicted").numpy()
            peak = float(heat.max())
            heat = heat / peak if peak > 0 else heat
            record[f"{kind}_peak_xy"] = list(map(int, np.unravel_index(heat.argmax(), heat.shape)[::-1])) if peak > 0 else None
            ax.imshow(picture)
            ax.imshow(heat, cmap="inferno", vmin=0, vmax=1, alpha=0.75 * heat)
            ax.set_title(f"{kind.capitalize()}: {data.classes[label]} ({probabilities[label]:.1%})",
                         fontsize=9)
        for ax in axs:
            ax.axis("off")
        metrics.append(record)
    fig.savefig(out / "gradcam.png", dpi=220)
    plt.close(fig)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("augmented", type=Path)
    parser.add_argument("--out", required=True, type=Path,
                        help="Figure directory containing error_examples.csv")
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = CIFAR10(DATA_DIR, train=False, download=False)
    comparison = compare_predictions(args.baseline, args.augmented, data)
    (args.out / "paired_comparison.json").write_text(json.dumps(comparison, indent=2),
                                                    encoding="utf-8")
    examples = show_gradcam(args.augmented, args.out / "error_examples.csv", data, args.out)
    (args.out / "gradcam_examples.json").write_text(json.dumps(examples, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
