"""Baseline CNN for 32-by-32 CIFAR-10 images."""

import argparse
import math

import torch
from torch import nn


def conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),
    )


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            conv_block(32, 64),
            conv_block(64, 128),
        )
        self.flatten = nn.Flatten()
        self.classifier = nn.Linear(128 * 4 * 4, 10)

    def forward(self, images):
        features = self.features(images)
        return self.classifier(self.flatten(features))


def check_batch():
    """Check one real training batch through a forward and backward pass."""
    from dataset import SEED, make_train_val_loaders

    torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_loader, _ = make_train_val_loaders()
    images, labels = next(iter(train_loader))
    model = BaselineCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    with torch.no_grad():
        features = images
        print(f"Input: {tuple(features.shape)}")
        for number, block in enumerate(model.features, start=1):
            # Use eval mode during the shape trace to keep BatchNorm state intact.
            block.eval()
            features = block(features)
            print(f"Block {number}: {tuple(features.shape)}")

    model.train()
    weights_before = model.classifier.weight.detach().clone()
    optimizer.zero_grad()
    logits = model(images)
    if logits.shape != (len(labels), 10):
        raise ValueError(f"Unexpected output shape: {tuple(logits.shape)}")
    loss = nn.CrossEntropyLoss()(logits, labels)
    if not math.isfinite(loss.item()):
        raise ValueError("Non-finite loss on the first training batch")
    loss.backward()
    optimizer.step()
    if torch.equal(weights_before, model.classifier.weight):
        raise RuntimeError("The optimizer did not update the classifier")

    parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Logits: {tuple(logits.shape)}; trainable parameters: {parameter_count:,}")
    print(f"Cross-entropy: {loss.item():.4f}; classifier weights updated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-batch", action="store_true", help="Check one real batch")
    args = parser.parse_args()
    if args.check_batch:
        check_batch()
    else:
        parser.print_help()
