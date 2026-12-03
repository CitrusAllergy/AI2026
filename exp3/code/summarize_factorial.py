"""Summarize the full-data crop × flip × learning-rate validation experiment."""

import argparse
import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean

import torch


RUNS = {
    (0, 0, 0): "baseline_2threads",
    (0, 0, 1): "lr_schedule",
    (0, 1, 0): "flip_2threads",
    (0, 1, 1): "flip_lr_schedule_2threads",
    (1, 0, 0): "crop_2threads",
    (1, 0, 1): "crop_lr_schedule_2threads",
    (1, 1, 0): "both_2threads",
    (1, 1, 1): "both_lr_schedule_2threads",
}
FACTORS = ("crop", "flip", "lr_schedule")
METRICS = ("train_loss", "train_accuracy", "val_loss", "val_accuracy", "learning_rate")


def read_run(path, config):
    crop, flip, schedule = config
    expected_augmentation = {(0, 0): "none", (1, 0): "crop", (0, 1): "flip", (1, 1): "both"}
    with (path / "history.csv").open(newline="", encoding="utf-8") as stream:
        history = list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in history] != list(range(1, 9)):
        raise ValueError(f"{path.name} does not have eight complete epochs")
    expected_lr = [0.001] * 4 + [0.0003 if schedule else 0.001] * 4
    if [float(row["learning_rate"]) for row in history] != expected_lr:
        raise ValueError(f"{path.name} has an unexpected learning-rate history")
    best = max(history, key=lambda row: float(row["val_accuracy"]))
    checkpoint = torch.load(path / "best.pt", map_location="cpu", weights_only=True)
    if (checkpoint["seed"] != 42 or checkpoint["augmentation"] != expected_augmentation[crop, flip]
            or bool(checkpoint["lr_schedule"]) != bool(schedule)
            or checkpoint["smoke"] or checkpoint["pilot"]
            or checkpoint["epoch"] != int(best["epoch"])
            or checkpoint["val_accuracy"] != float(best["val_accuracy"])):
        raise ValueError(f"{path.name} checkpoint does not match the experiment")
    row = {**dict(zip(FACTORS, config)), "run": path.name,
           "best_epoch": int(best["epoch"]), "best_val_accuracy": float(best["val_accuracy"]),
           "val_loss_at_best_epoch": float(best["val_loss"]),
           "epoch8_val_accuracy": float(history[-1]["val_accuracy"])}
    return history, row


def estimate_effects(rows, metric):
    """Marginal differences and pairwise differences of differences in percentage points."""
    values = {config: 100 * row[metric] for config, row in rows.items()}
    simple = {}
    averages = {}
    for i, factor in enumerate(FACTORS):
        comparisons = []
        for off in (key for key in RUNS if key[i] == 0):
            on = off[:i] + (1,) + off[i + 1:]
            comparisons.append({
                **{name: bit for j, (name, bit) in enumerate(zip(FACTORS, off)) if j != i},
                "effect_pp": round(values[on] - values[off], 4),
            })
        simple[factor] = comparisons
        averages[factor] = round(mean(row["effect_pp"] for row in comparisons), 4)
    interactions = {}
    for first, second, other in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        differences = []
        for bit in (0, 1):
            cell = {}
            for a, b in product((0, 1), repeat=2):
                config = [0, 0, 0]
                config[first], config[second], config[other] = a, b, bit
                cell[a, b] = values[tuple(config)]
            differences.append(cell[1, 1] - cell[1, 0] - cell[0, 1] + cell[0, 0])
        interactions[f"{FACTORS[first]}_x_{FACTORS[second]}"] = round(mean(differences), 4)
    return {"average_effect_pp": averages, "conditional_effects_pp": simple,
            "average_pairwise_interaction_pp": interactions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows, histories = {}, {}
    for config, name in RUNS.items():
        histories[config], rows[config] = read_run(args.results / name, config)

    prefix_matches = {}
    for crop, flip in product((0, 1), repeat=2):
        fixed = histories[crop, flip, 0][:4]
        scheduled = histories[crop, flip, 1][:4]
        prefix_matches[f"crop{crop}_flip{flip}"] = all(
            first[metric] == second[metric]
            for first, second in zip(fixed, scheduled) for metric in METRICS
        )

    best = max(rows.values(), key=lambda row: row["best_val_accuracy"])
    summary = {
        "seed": 42, "epochs": 8, "threads": 2, "batch_size": 128,
        "train_samples": 45000, "val_samples": 5000, "optimizer": "Adam",
        "test_evaluated_in_this_analysis": False,
        "first_four_epochs_match_by_augmentation": prefix_matches,
        "best_run": best,
        "effects_on_best_val_accuracy": estimate_effects(rows, "best_val_accuracy"),
        "effects_on_epoch8_val_accuracy": estimate_effects(rows, "epoch8_val_accuracy"),
        "runs": list(rows.values()),
    }
    out = args.results / "factorial_full"
    out.mkdir(exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out / "validation.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=best.keys())
        writer.writeheader()
        writer.writerows(rows.values())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
