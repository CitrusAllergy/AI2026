"""Prepare a reproducible CIFAR-10 split and build PyTorch loaders."""

import argparse
import json
import pickle
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SPLIT_PATH = DATA_DIR / "splits" / "seed42.json"
SEED = 42
VAL_PER_CLASS = 500
AUGMENTATION_MODES = ("none", "crop", "flip", "both")


def prepare_split():
    """Split the official training set without reading the test batch."""
    by_class = [[] for _ in range(10)]
    index = 0
    for batch in range(1, 6):
        path = DATA_DIR / "cifar-10-batches-py" / f"data_batch_{batch}"
        with path.open("rb") as stream:
            labels = pickle.load(stream, encoding="bytes")[b"labels"]
        for label in labels:
            by_class[label].append(index)
            index += 1
    if any(len(indices) != 5000 for indices in by_class):
        raise ValueError("Expected 5000 images per class in the official training set")

    rng = random.Random(SEED)
    train, val = [], []
    for indices in by_class:
        rng.shuffle(indices)
        val.extend(indices[:VAL_PER_CLASS])
        train.extend(indices[VAL_PER_CLASS:])
    split = {"seed": SEED, "val_per_class": VAL_PER_CLASS,
             "train": sorted(train), "val": sorted(val)}
    SPLIT_PATH.parent.mkdir(exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(split), encoding="utf-8")
    return split


def image_transform(augment=False, *, augmentation=None):
    from torchvision import transforms

    # A fixed transform maps RGB channels from [0, 1] to [-1, 1].
    base = [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    mode = augmentation if augmentation is not None else ("both" if augment else "none")
    if mode not in AUGMENTATION_MODES:
        raise ValueError(f"Unknown augmentation mode: {mode}")
    extra = []
    if mode in ("crop", "both"):
        extra.append(transforms.RandomCrop(32, padding=4))
    if mode in ("flip", "both"):
        extra.append(transforms.RandomHorizontalFlip())
    return transforms.Compose(extra + base)


def stratified_subset(indices, targets, per_class):
    pools = [[] for _ in range(10)]
    for index in indices:
        pools[targets[index]].append(index)
    rng = random.Random(SEED)
    return sorted(index for pool in pools for index in rng.sample(pool, per_class))


def make_train_val_loaders(batch_size=128, augment=False, *, augmentation=None, pilot=False):
    """Share indices across runs and apply random transforms only to training."""
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets

    if not SPLIT_PATH.exists():
        prepare_split()
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_data = datasets.CIFAR10(DATA_DIR, train=True, download=False,
                                  transform=image_transform(augment, augmentation=augmentation))
    val_data = datasets.CIFAR10(DATA_DIR, train=True, download=False,
                                transform=image_transform())
    train_indices, val_indices = split["train"], split["val"]
    if pilot:
        train_indices = stratified_subset(train_indices, train_data.targets, 128)
        val_indices = stratified_subset(val_indices, val_data.targets, 64)
    train = DataLoader(Subset(train_data, train_indices), batch_size=batch_size,
                       shuffle=True, generator=torch.Generator().manual_seed(SEED))
    val = DataLoader(Subset(val_data, val_indices), batch_size=batch_size)
    return train, val


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-batch", action="store_true",
                        help="Read one training batch and one validation batch")
    args = parser.parse_args()
    split = prepare_split()
    print(f"Train: {len(split['train'])}; validation: {len(split['val'])}")
    print(f"Split file: {SPLIT_PATH}")
    if args.check_batch:
        train, val = make_train_val_loaders()
        for name, loader in (("train", train), ("validation", val)):
            images, labels = next(iter(loader))
            if images.shape[1:] != (3, 32, 32) or labels.shape != images.shape[:1]:
                raise ValueError(f"Unexpected {name} batch shape")
            if images.min().item() < -1 or images.max().item() > 1:
                raise ValueError(f"Unexpected {name} pixel range")
            if labels.min().item() < 0 or labels.max().item() >= 10:
                raise ValueError(f"Unexpected {name} class index")
            print(f"{name}: images {tuple(images.shape)} {images.dtype}, "
                  f"labels {tuple(labels.shape)} {labels.dtype}")


if __name__ == "__main__":
    main()
