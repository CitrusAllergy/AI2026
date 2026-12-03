"""Compare high- and low-Grad-CAM occlusion on the same error examples."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import torch
from torchvision.datasets import CIFAR10

from analyze_results import gradcam_forward, gradcam_heatmap
from dataset import DATA_DIR, image_transform
from model import BaselineCNN

PATCH_SIZE = 8
STRIDE = 4


def select_regions(heat):
    """Choose equal-size non-overlapping patches on a fixed grid."""
    size = PATCH_SIZE
    patches = [(y, x) for y in range(0, 33 - size, STRIDE)
               for x in range(0, 33 - size, STRIDE)]

    def value(pos):
        y, x = pos
        return heat[y:y + size, x:x + size].mean().item()

    high = max(patches, key=value)
    hy, hx = high
    disjoint = [p for p in patches if abs(p[0] - hy) >= size or abs(p[1] - hx) >= size]
    return high, min(disjoint, key=value)


def probe_image(model, image, predicted, index):
    features, scores = gradcam_forward(model, image)
    if scores.argmax(dim=1).item() != predicted:
        raise ValueError(f"Logged prediction disagrees with checkpoint for {index}")
    heat = gradcam_heatmap(scores, features, predicted)
    high, low = select_regions(heat)
    masks = image.repeat(2, 1, 1, 1)
    for mask, (y, x) in zip(masks, (high, low)):
        # A normalized value of zero corresponds to mid-gray in all channels.
        mask[:, y:y + PATCH_SIZE, x:x + PATCH_SIZE] = 0
    original = scores[0, predicted].item()
    with torch.inference_mode():
        high_score, low_score = model(masks)[:, predicted].tolist()
    return {"high_y": high[0], "high_x": high[1], "low_y": low[0], "low_x": low[1],
            "original_score": original, "high_drop": original - high_score,
            "low_drop": original - low_score}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--figures", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    data = CIFAR10(DATA_DIR, train=False, download=False, transform=image_transform())
    with (args.figures / "error_examples.csv").open(encoding="utf-8", newline="") as stream:
        examples = list(csv.DictReader(stream))
    model = BaselineCNN()
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = []
    for example in examples:
        index = int(example["test_index"])
        image, label = data[index]
        if data.classes[label] != example["true"]:
            raise ValueError(f"Logged label disagrees with dataset for {index}")
        record = probe_image(model, image.unsqueeze(0), data.class_to_idx[example["prediction"]], index)
        rows.append({"test_index": index, "true": example["true"],
                     "prediction": example["prediction"], **record})
    with (args.figures / "occlusion_examples.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"samples": len(rows), "patch_size": PATCH_SIZE, "stride": STRIDE,
               "mean_high_drop": mean(row["high_drop"] for row in rows),
               "mean_low_drop": mean(row["low_drop"] for row in rows),
               "higher_drop_at_hotspot": sum(row["high_drop"] > row["low_drop"] for row in rows)}
    (args.figures / "occlusion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
