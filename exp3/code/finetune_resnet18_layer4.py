"""Unfreeze ResNet18's final residual stage and train it with the CIFAR-10 head."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10
from torchvision.models import ResNet18_Weights, resnet18

from dataset import DATA_DIR, SEED, SPLIT_PATH
from train import run_epoch
from train_resnet18_frozen import prepare_images


class ResNetTail(nn.Sequential):
    def train(self, mode=True):
        super().train(mode)
        # Train scale and bias while keeping the pretrained running statistics fixed.
        for layer in self.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self


def run_head_control(frozen_run, saved, out, epochs, head_lr):
    loaders = {}
    for split in ("train", "val"):
        cache = torch.load(frozen_run / f"features_{split}.pt", map_location="cpu", weights_only=True)
        loaders[split] = DataLoader(TensorDataset(cache["features"], cache["labels"]), batch_size=128,
                                    shuffle=split == "train",
                                    generator=torch.Generator().manual_seed(SEED))
    head = nn.Linear(512, 10)
    head.load_state_dict(saved["head"])
    optimizer = torch.optim.Adam(head.parameters(), lr=head_lr)
    criterion = nn.CrossEntropyLoss()
    best = -1
    with (out / "head_only_control.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, epochs + 1):
            training = run_epoch(head, loaders["train"], criterion, optimizer)
            validation = run_epoch(head, loaders["val"], criterion)
            writer.writerow([epoch, *training, *validation])
            best = max(best, validation[1])
    print(f"Head-only continuation control: best validation {best:.2%}", flush=True)
    return best


def extract_prefix(prefix, images, targets, indices, image_size, mean, std, name):
    start = perf_counter()
    features = None
    with torch.no_grad():
        for offset, ids in enumerate(indices.split(128), start=1):
            activation = prefix(prepare_images(images[ids], image_size, mean, std))
            if features is None:
                features = torch.empty((len(indices), *activation.shape[1:]),
                                       memory_format=torch.channels_last)
            start_idx = (offset - 1) * 128
            count = start_idx + len(ids)
            features[start_idx:count].copy_(activation)
            if offset % 20 == 0 or count == len(indices):
                print(f"Frozen prefix {name}: {count:,}/{len(indices):,}, "
                      f"{perf_counter() - start:.1f}s", flush=True)
    return TensorDataset(features, targets[indices]), perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--frozen-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("The epoch and thread counts must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    frozen = json.loads((args.frozen_run / "summary.json").read_text(encoding="utf-8"))
    saved = torch.load(args.frozen_run / "best.pt", map_location="cpu", weights_only=True)
    split_bytes = SPLIT_PATH.read_bytes()
    split_sha = hashlib.sha256(split_bytes).hexdigest()
    with args.weights.open("rb") as stream:
        weight_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if (split_sha != frozen["split_sha256"] or weight_sha != saved["weights_sha256"]
            or saved["epoch"] != frozen["best_epoch"]):
        raise ValueError("The split, pretrained weights, or saved classifier differ from the frozen run")
    image_size = saved["image_size"]
    args.out.mkdir(parents=True, exist_ok=False)
    full = resnet18(weights=None)
    full.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    full.fc = nn.Linear(512, 10)
    full.fc.load_state_dict(saved["head"])
    prefix = nn.Sequential(full.conv1, full.bn1, full.relu, full.maxpool,
                           full.layer1, full.layer2, full.layer3)
    prefix.requires_grad_(False).eval().to(memory_format=torch.channels_last)
    tail = ResNetTail(full.layer4, full.avgpool, nn.Flatten(), full.fc)
    tail.to(memory_format=torch.channels_last)
    reference = ResNet18_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor(reference.mean).view(1, 3, 1, 1)
    std = torch.tensor(reference.std).view(1, 3, 1, 1)
    split = json.loads(split_bytes)
    data = CIFAR10(DATA_DIR, train=True, download=False)
    images = torch.from_numpy(data.data)
    targets = torch.tensor(data.targets)
    loaders = {}
    extraction_seconds = {}
    for name in ("train", "val"):
        tensors, seconds = extract_prefix(
            prefix, images, targets, torch.tensor(split[name]), image_size, mean, std, name)
        extraction_seconds[name] = seconds
        loaders[name] = DataLoader(tensors, batch_size=128, shuffle=name == "train",
                                   generator=torch.Generator().manual_seed(SEED))
    del images, targets, data

    criterion = nn.CrossEntropyLoss()
    stage_lr, head_lr = 0.0001, 0.0003
    control_accuracy = run_head_control(args.frozen_run, saved, args.out, args.epochs, head_lr)
    optimizer = torch.optim.Adam([{"params": full.layer4.parameters(), "lr": stage_lr},
                                  {"params": full.fc.parameters(), "lr": head_lr}])
    initial_loss, initial_accuracy = run_epoch(tail, loaders["val"], criterion)
    if abs(initial_accuracy - saved["val_accuracy"]) > 1 / len(split["val"]) + 1e-8:
        raise ValueError("Restored model does not reproduce the frozen validation result")
    print(f"Restored validation: {initial_accuracy:.2%}, loss {initial_loss:.4f}", flush=True)
    best_accuracy, best_epoch, best_loss = -1, None, None
    with (args.out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy", "seconds"])
        for epoch in range(1, args.epochs + 1):
            start = perf_counter()
            train_loss, train_accuracy = run_epoch(tail, loaders["train"], criterion, optimizer)
            val_loss, val_accuracy = run_epoch(tail, loaders["val"], criterion)
            seconds = perf_counter() - start
            writer.writerow([epoch, train_loss, train_accuracy, val_loss, val_accuracy, seconds])
            stream.flush()
            if val_accuracy > best_accuracy:
                best_epoch, best_accuracy, best_loss = epoch, val_accuracy, val_loss
                torch.save({"layer4": full.layer4.state_dict(), "head": full.fc.state_dict(),
                            "epoch": epoch, "val_accuracy": val_accuracy, "image_size": image_size,
                            "weights_sha256": weight_sha}, args.out / "best.pt")
            print(f"Fine-tune epoch {epoch}: loss {train_loss:.4f}/{val_loss:.4f}, "
                  f"accuracy {train_accuracy:.2%}/{val_accuracy:.2%}, {seconds:.1f}s", flush=True)
    summary = {"architecture": "ResNet18", "frozen_run": args.frozen_run.name,
               "start_epoch_of_frozen_head": saved["epoch"], "image_size": image_size,
               "trainable_parts": ["layer4", "fc"], "batchnorm_running_statistics": "frozen",
               "trainable_parameters": sum(p.numel() for p in tail.parameters()),
               "train_samples": len(split["train"]), "val_samples": len(split["val"]),
               "optimizer": "Adam", "lr_layer4": stage_lr, "lr_head": head_lr,
               "seed": SEED, "threads": args.threads, "batch_size": 128, "epochs": args.epochs,
               "split_sha256": split_sha, "weights_sha256": weight_sha,
               "start_val_accuracy": initial_accuracy, "start_val_loss": initial_loss,
               "head_only_control_best_val_accuracy": control_accuracy,
               "best_epoch": best_epoch, "best_val_accuracy": best_accuracy,
               "val_loss_at_best_epoch": best_loss, "feature_extraction_seconds": extraction_seconds,
               "test_evaluated": False}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
