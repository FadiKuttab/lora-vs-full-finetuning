"""Validate a Colab ZIP and write its tables to a new directory."""
import argparse
import csv
import io
import math
import zipfile
from pathlib import Path

RANKS = {"frozen": 0, "lora4": 4, "lora": 8, "lora16": 16, "full": 0}


def read(archive, name):
    with archive.open(name) as stream:
        return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")))


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate(method, row, epochs):
    """Check one fixed-budget experiment and derive its test count."""
    rank = RANKS[method]
    expected = 67012685 if method == "full" else 649805 + 18432 * rank
    correct = float(row["test_accuracy"]) * 3080
    checks = {
        "epoch order": [int(e["epoch"]) for e in epochs] == [1, 2, 3],
        "method": all(e["method"] == method for e in [row, *epochs]),
        "settings": row["epochs"] == "3" and row["seed"] == "42",
        "learning rate": float(row["learning_rate"]) == (3e-5 if method == "full" else 3e-4),
        "time": math.isclose(sum(float(e["epoch_time"]) for e in epochs),
                             float(row["training_time_seconds"])),
        "peak memory": max(float(e["peak_memory_MiB"]) for e in epochs)
                       == float(row["peak_gpu_memory_MiB"]),
        "parameters": int(row["trainable_parameters"]) == expected,
        "weight size": math.isclose(float(row["trainable_weights_MiB"]), expected * 4 / 2**20),
        "test count": 0 <= correct <= 3080 and math.isclose(correct, round(correct)),
        "test F1": 0 <= float(row["test_macro_f1"]) <= 1,
        "validation": all(0 <= float(e[k]) <= 1 for e in epochs
                          for k in ("validation_f1", "validation_accuracy")),
    }
    for field, ok in checks.items():
        if not ok:
            raise ValueError(f"{method} failed validation for {field}")
    return round(correct)


def main(path, destination):
    results, history = [], []
    with zipfile.ZipFile(path) as archive:
        for method, rank in RANKS.items():
            row, = read(archive, f"{method}_results.csv")
            epochs = read(archive, f"{method}_history.csv")
            correct = validate(method, row, epochs)
            row.update(rank=rank or "", alpha=2 * rank or "", correct=correct)
            results.append(row)
            history.extend(epochs)
        images = {name: archive.read(name) for name in
                  ("class_distribution.png", "class_distribution.pdf")}
    if len({r["gpu"] for r in results}) != 1:
        raise ValueError("Runs used different GPUs")
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "figures").mkdir()
    for name, image in images.items():
        (destination / "figures" / name).write_bytes(image)
    write(destination / "summary.csv", results)
    write(destination / "epochs.csv", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path, help="New folder for this run")
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a new directory to avoid overwriting existing results.")
    main(args.archive, args.destination)
