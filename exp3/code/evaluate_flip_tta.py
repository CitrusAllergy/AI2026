"""Compare original-only prediction and two-view flip averaging on validation."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from dataset import DATA_DIR, SPLIT_PATH, image_transform
from model import BaselineCNN


def load_model(run):
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    if checkpoint["smoke"] or checkpoint["pilot"]:
        raise ValueError("Use a checkpoint from the full training set")
    model = BaselineCNN().to(memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ensemble-with", type=Path, help="Average with a second CNN after flip averaging")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model, checkpoint = load_model(args.run)
    partner, partner_checkpoint = load_model(args.ensemble_with) if args.ensemble_with else (None, None)
    args.out.mkdir(parents=True, exist_ok=False)
    indices = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))["val"]
    data = CIFAR10(DATA_DIR, train=True, download=False, transform=image_transform())
    loader = DataLoader(Subset(data, indices), batch_size=128)
    criterion = nn.CrossEntropyLoss(reduction="sum")
    totals = {"original_loss": 0.0, "averaged_loss": 0.0}
    rows = []
    ensemble_predictions = []
    ensemble_loss = 0.0
    start = perf_counter()
    with torch.inference_mode():
        for images, labels in loader:
            original = model(images)
            flipped = images.flip(dims=(-1,))
            averaged = (original + model(flipped)) / 2
            totals["original_loss"] += criterion(original, labels).item()
            totals["averaged_loss"] += criterion(averaged, labels).item()
            rows.extend(zip(labels.tolist(), original.argmax(1).tolist(), averaged.argmax(1).tolist()))
            if partner is not None:
                partner_average = (partner(images) + partner(flipped)) / 2
                combined = (averaged + partner_average) / 2
                ensemble_predictions.extend(combined.argmax(1).tolist())
                ensemble_loss += criterion(combined, labels).item()
    if len(rows) != len(indices):
        raise ValueError("Validation predictions do not match the split size")
    correct_original = sum(true == direct for true, direct, _ in rows)
    correct_averaged = sum(true == avg for true, _, avg in rows)
    gains = sum(true != direct and true == avg for true, direct, avg in rows)
    losses = sum(true == direct and true != avg for true, direct, avg in rows)
    summary = {"run": args.run.name, "checkpoint_epoch": checkpoint["epoch"],
               "dataset": "validation", "samples": len(rows),
               "original_accuracy": correct_original / len(rows),
               "averaged_accuracy": correct_averaged / len(rows),
               "original_loss": totals["original_loss"] / len(rows),
               "averaged_loss": totals["averaged_loss"] / len(rows),
               "corrected": gains, "new_errors": losses, "seconds": perf_counter() - start}
    if partner is not None:
        ensemble_correct = sum(row[0] == prediction for row, prediction in zip(rows, ensemble_predictions))
        summary["ensemble"] = {
            "second_run": args.ensemble_with.name, "second_epoch": partner_checkpoint["epoch"],
            "accuracy": ensemble_correct / len(rows), "loss": ensemble_loss / len(rows),
            "corrected_vs_single_tta": sum(true != avg and true == pred
                                           for (true, _, avg), pred in zip(rows, ensemble_predictions)),
            "new_errors_vs_single_tta": sum(true == avg and true != pred
                                           for (true, _, avg), pred in zip(rows, ensemble_predictions)),
        }
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        header = ["train_archive_index", "true", "original_prediction", "averaged_prediction"]
        if partner is not None:
            header.append("ensemble_prediction")
        writer.writerow(header)
        for position, (index, (true, direct, avg)) in enumerate(zip(indices, rows)):
            row = [index, data.classes[true], data.classes[direct], data.classes[avg]]
            if partner is not None:
                row.append(data.classes[ensemble_predictions[position]])
            writer.writerow(row)
    (args.out / "validation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
