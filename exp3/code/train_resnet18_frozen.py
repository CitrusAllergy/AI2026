"""Train a CIFAR-10 classifier on frozen ImageNet ResNet18 features."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

from dataset import DATA_DIR, SEED, SPLIT_PATH
from train import run_epoch


def prepare_images(images, image_size, mean, std):
    batch = images.permute(0, 3, 1, 2).to(torch.float32).div_(255)
    batch = interpolate(batch, size=(image_size, image_size), mode="bilinear",
                        align_corners=False, antialias=True)
    return ((batch - mean) / std).contiguous(memory_format=torch.channels_last)


def extract_features(backbone, images, labels, indices, image_size, mean, std, split):
    features = torch.empty((len(indices), 512), dtype=torch.float32)
    start = perf_counter()
    with torch.inference_mode():
        for offset, ids in enumerate(indices.split(128)):
            batch = prepare_images(images[ids], image_size, mean, std)
            result = backbone(batch)
            features[offset * 128:offset * 128 + len(ids)].copy_(result)
            count = min((offset + 1) * 128, len(indices))
            if (offset + 1) % 20 == 0 or count == len(indices):
                print(f"Features {split}: {count:,}/{len(indices):,}, "
                      f"{perf_counter() - start:.1f}s", flush=True)
    if not torch.isfinite(features).all():
        raise ValueError(f"{split} feature cache contains non-finite values")
    return features, labels[indices], perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    if args.image_size < 32 or args.threads < 1 or args.epochs < 1:
        parser.error("Use an image size of at least 32 and positive counts")
    weights = ResNet18_Weights.IMAGENET1K_V1
    with args.weights.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if not digest.startswith("f37072fd"):
        parser.error("The weights do not match Torchvision's ImageNet ResNet18 checkpoint")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    backbone = resnet18(weights=None)
    backbone.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    backbone.fc = nn.Identity()
    backbone.requires_grad_(False).eval().to(memory_format=torch.channels_last)
    reference_transform = weights.transforms()
    mean = torch.tensor(reference_transform.mean).view(1, 3, 1, 1)
    std = torch.tensor(reference_transform.std).view(1, 3, 1, 1)
    data = CIFAR10(DATA_DIR, train=True, download=False)
    images = torch.from_numpy(data.data)
    labels = torch.tensor(data.targets)
    split_bytes = SPLIT_PATH.read_bytes()
    split = json.loads(split_bytes)
    loaders = {}
    extraction_seconds = {}
    for name in ("train", "val"):
        features, targets, seconds = extract_features(
            backbone, images, labels, torch.tensor(split[name]), args.image_size, mean, std, name)
        extraction_seconds[name] = seconds
        torch.save({"features": features, "labels": targets}, args.out / f"features_{name}.pt")
        loaders[name] = DataLoader(
            TensorDataset(features, targets), batch_size=128, shuffle=name == "train",
            generator=torch.Generator().manual_seed(SEED))

    head = nn.Linear(512, 10)
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_epoch, best_accuracy = None, -1
    best_loss = None
    with (args.out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            train_loss, train_accuracy = run_epoch(head, loaders["train"], criterion, optimizer)
            val_loss, val_accuracy = run_epoch(head, loaders["val"], criterion)
            seconds = perf_counter() - start
            writer.writerow([epoch, train_loss, train_accuracy, val_loss, val_accuracy, seconds])
            stream.flush()
            if val_accuracy > best_accuracy:
                best_epoch, best_accuracy, best_loss = epoch, val_accuracy, val_loss
                torch.save({"head": head.state_dict(), "epoch": epoch,
                            "val_accuracy": val_accuracy, "image_size": args.image_size,
                            "weights": weights.name, "weights_sha256": digest},
                           args.out / "best.pt")
            print(f"Head epoch {epoch}: loss {train_loss:.4f}/{val_loss:.4f}, "
                  f"accuracy {train_accuracy:.2%}/{val_accuracy:.2%}, {seconds:.1f}s", flush=True)

    summary = {"architecture": "ResNet18", "weights": weights.name, "weights_url": weights.url,
               "weights_sha256": digest, "backbone_frozen": True,
               "trainable_parameters": sum(p.numel() for p in head.parameters()),
               "image_size": args.image_size, "preprocessing": "bilinear resize and ImageNet normalization",
               "augmentation": "none", "prediction": "original_only",
               "train_samples": len(split["train"]), "val_samples": len(split["val"]),
               "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
               "seed": SEED, "threads": args.threads, "batch_size": 128, "epochs": args.epochs,
               "optimizer": "Adam", "learning_rate": 0.001, "best_epoch": best_epoch,
               "best_val_accuracy": best_accuracy, "val_loss_at_best_epoch": best_loss,
               "feature_extraction_seconds": extraction_seconds, "test_evaluated": False}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
