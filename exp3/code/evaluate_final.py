"""Evaluate the settings locked on validation, using the official test split once."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

from dataset import DATA_DIR
from evaluate_flip_tta import load_model
from train_resnet18_frozen import prepare_images


def save_results(out, names, labels, predictions, runs):
    out.mkdir(parents=True, exist_ok=False)
    summary = {"split": "official_test", "samples": len(labels), "runs": {}}
    for key, predicted in predictions.items():
        confusion = torch.bincount(labels * 10 + predicted, minlength=100).reshape(10, 10)
        if confusion.sum(1).tolist() != [1000] * 10:
            raise ValueError("The test split must contain exactly 1000 images per class")
        summary["runs"][key] = {**runs[key], "accuracy": confusion.diag().sum().item() / len(labels),
                               "per_class_accuracy": dict(zip(names, (confusion.diag() / 1000).tolist()))}
        with (out / f"{key}_confusion.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true / predicted", *names])
            writer.writerows([name, *counts] for name, counts in zip(names, confusion.tolist()))
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_index", "true", *predictions])
        writer.writerows([i, names[label], *(names[int(pred[i])] for pred in predictions.values())]
                         for i, label in enumerate(labels.tolist()))
    (out / "test_metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    baseline, b = load_model(args.results / "baseline_2threads")
    cnn, c = load_model(args.results / "flip_lr_schedule_16epochs")
    r = torch.load(args.results / "resnet18_layer4" / "best.pt", map_location="cpu", weights_only=True)
    with args.weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != r["weights_sha256"]:
            raise ValueError("ResNet18 pretraining file differs from the fine-tuning run")
    resnet = resnet18(weights=None)
    resnet.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    resnet.layer4.load_state_dict(r["layer4"])
    resnet.fc = nn.Linear(512, 10)
    resnet.fc.load_state_dict(r["head"])
    resnet.eval().to(memory_format=torch.channels_last)
    reference = ResNet18_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(reference.mean).view(1, 3, 1, 1)
    std = torch.tensor(reference.std).view(1, 3, 1, 1)
    data = CIFAR10(DATA_DIR, train=False, download=False)
    images = torch.from_numpy(data.data)
    runs = {"baseline": {"epoch": b["epoch"], "views": 1},
            "cnn_original": {"epoch": c["epoch"], "views": 1},
            "cnn_flip": {"epoch": c["epoch"], "views": 2},
            "resnet18": {"epoch": r["epoch"], "views": 1}}
    predictions = {key: [] for key in runs}
    with torch.inference_mode():
        for i, batch in enumerate(images.split(128), start=1):
            normalized = batch.permute(0, 3, 1, 2).to(torch.float32).div_(127.5).sub_(1)
            cnn_scores = cnn(normalized)
            logits = {
                "baseline": baseline(normalized),
                "cnn_original": cnn_scores,
                "cnn_flip": (cnn_scores + cnn(normalized.flip((-1,)))) / 2,
                "resnet18": resnet(prepare_images(batch, r["image_size"], mean, std)),
            }
            for key, value in logits.items():
                predictions[key].append(value.argmax(1))
            if i % 25 == 0:
                print(f"Test predictions: {i * 128:,}/{len(images):,}", flush=True)
    summary = save_results(args.out, data.classes, torch.tensor(data.targets),
                           {key: torch.cat(parts) for key, parts in predictions.items()}, runs)
    for key, result in summary["runs"].items():
        print(f"{key}: test accuracy {result['accuracy']:.2%}")


if __name__ == "__main__":
    main()
