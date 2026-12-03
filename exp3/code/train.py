"""Train the same baseline CNN with or without training augmentation."""

import argparse
import csv
from itertools import islice
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from dataset import AUGMENTATION_MODES, SEED, make_train_val_loaders
from model import BaselineCNN


def run_epoch(model, batches, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            if training:
                optimizer.zero_grad()
            scores = model(images)
            loss = criterion(scores, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    switches = parser.add_mutually_exclusive_group()
    switches.add_argument("--augment", action="store_const", const="both", dest="augmentation",
                          help="Shorthand for --augmentation both")
    switches.add_argument("--augmentation", choices=AUGMENTATION_MODES)
    parser.set_defaults(augmentation="none")
    parser.add_argument("--lr-schedule", action="store_true",
                        help="Use 0.001 for four epochs, then 0.0003")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Only process two batches per split")
    parser.add_argument("--pilot", action="store_true", help="Use fixed stratified 1280/640 subsets")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("--epochs and --threads must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    train, val = make_train_val_loaders(augmentation=args.augmentation, pilot=args.pilot)
    model = BaselineCNN().to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    fields = ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy",
              "seconds", "learning_rate"]
    best_accuracy = -1.0
    with (args.out / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for epoch in range(1, (1 if args.smoke else args.epochs) + 1):
            start = perf_counter()
            learning_rate = 0.0003 if args.lr_schedule and epoch >= 5 else 0.001
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            train_batches = islice(train, 2) if args.smoke else train
            val_batches = islice(val, 2) if args.smoke else val
            train_loss, train_accuracy = run_epoch(model, train_batches, criterion, optimizer)
            val_loss, val_accuracy = run_epoch(model, val_batches, criterion)
            seconds = perf_counter() - start
            writer.writerow([epoch, train_loss, train_accuracy, val_loss, val_accuracy,
                             seconds, learning_rate])
            stream.flush()
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save({"epoch": epoch, "model": model.state_dict(), "seed": SEED,
                            "augment": args.augmentation != "none",
                            "augmentation": args.augmentation, "lr_schedule": args.lr_schedule,
                            "val_accuracy": val_accuracy,
                            "smoke": args.smoke, "pilot": args.pilot}, args.out / "best.pt")
            print(f"Epoch {epoch}: loss {train_loss:.4f}/{val_loss:.4f}, "
                  f"accuracy {train_accuracy:.2%}/{val_accuracy:.2%}, "
                  f"lr {learning_rate:g}, {seconds:.1f}s", flush=True)


if __name__ == "__main__":
    main()
