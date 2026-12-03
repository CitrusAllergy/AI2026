"""Evaluate a selected checkpoint on the official CIFAR-10 test split."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from dataset import DATA_DIR, image_transform
from model import BaselineCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["smoke"] or checkpoint.get("pilot", False):
        parser.error("The checkpoint must come from the full training set")
    model = BaselineCNN().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    data = datasets.CIFAR10(DATA_DIR, train=False, download=False, transform=image_transform())
    loader = DataLoader(data, batch_size=128)
    confusion = torch.zeros(10, 10, dtype=torch.long)
    mistakes = []
    offset = 0
    with torch.inference_mode():
        for images, labels in loader:
            confidence, predicted = model(images).softmax(1).max(1)
            confusion += torch.bincount(labels * 10 + predicted, minlength=100).reshape(10, 10)
            for i in (predicted != labels).nonzero(as_tuple=True)[0].tolist():
                mistakes.append([offset + i, data.classes[labels[i]],
                                 data.classes[predicted[i]], confidence[i].item()])
            offset += len(labels)
    summary = {"epoch": checkpoint["epoch"], "augment": checkpoint["augment"],
               "augmentation": checkpoint.get("augmentation", "both" if checkpoint["augment"] else "none"),
               "lr_schedule": checkpoint.get("lr_schedule", False),
               "val_accuracy": checkpoint["val_accuracy"],
               "test_accuracy": confusion.diag().sum().item() / offset,
               "per_class_accuracy": dict(zip(data.classes,
                   (confusion.diag() / confusion.sum(1)).tolist()))}
    (args.run / "test_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (args.run / "confusion.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true / predicted", *data.classes])
        for name, counts in zip(data.classes, confusion.tolist()):
            writer.writerow([name, *counts])
    with (args.run / "mistakes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["test_index", "true", "prediction", "confidence"])
        writer.writerows(mistakes)
    print(f"Test accuracy: {summary['test_accuracy']:.2%}")


if __name__ == "__main__":
    main()
