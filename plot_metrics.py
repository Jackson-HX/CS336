# /// script
# dependencies = ["matplotlib>=3.8"]
# ///
"""Run with uv run plot_metrics.py checkpoints/RUN_NAME."""

import argparse
import csv
from pathlib import Path

from matplotlib.figure import Figure


def plot_metrics(run: Path) -> Path:
    with (run / "metrics.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise ValueError("No logged steps yet. Check the training log interval.")

    steps = [int(row["step"]) for row in rows]
    seconds = [float(row["elapsed_time"]) for row in rows]
    train = [float(row["train_loss"]) for row in rows]
    valid = [i for i, row in enumerate(rows) if row["val_loss"]]
    validation = [float(rows[i]["val_loss"]) for i in valid]

    fig = Figure(figsize=(11, 4.5), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    fig.suptitle(run.resolve().name, weight="bold")
    axes[0].set_ylabel("Cross-entropy loss (nats/token)")
    for ax, x, label in zip(axes, [steps, seconds], ["Training step", "Elapsed time (seconds)"]):
        ax.plot(x, train, color="#2066ad", linewidth=1.3, marker="." if len(rows) < 50 else None, label="Training")
        if valid:
            ax.plot([x[i] for i in valid], validation, "o-", color="#c45113", markersize=4, label="Validation")
        ax.set_xlabel(label)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)

    output = run / "learning_curves.png"
    fig.savefig(output, dpi=160)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot training and validation loss from metrics.csv.")
    parser.add_argument("run", type=Path, help="Experiment directory containing metrics.csv")
    args = parser.parse_args()
    try:
        print(plot_metrics(args.run))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
