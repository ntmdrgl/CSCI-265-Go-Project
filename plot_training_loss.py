"""Plot saved checkpoint losses: python plot_training_loss.py checkpoints/RUN"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def plot_training_loss(run_dir, output_dir="evaluations"):
    run_dir = Path(run_dir).resolve()
    rows = []
    for path in sorted(run_dir.glob("game_*.pt")):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        loss = checkpoint.get("training_loss")
        if loss is not None:
            rows.append({"checkpoint": str(path), "training_games": checkpoint["games_played"],
                         "training_steps": checkpoint["training_steps"], "training_loss": loss})
        del checkpoint
    if not rows:
        raise ValueError("Run directory contains no checkpoints with saved training losses")
    rows.sort(key=lambda row: row["training_games"])
    output = Path(output_dir) / run_dir.name
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training_loss.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    data = {"x_field": "training_games", "y_field": "training_loss", "rows": rows,
            "description": "Saved checkpoint losses; no smoothing or interpolation of missing updates"}
    (output / "training_loss.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot([row["training_games"] for row in rows], [row["training_loss"] for row in rows],
            linewidth=1.8, marker="o", markersize=3, label="MuZero")
    ax.set(title="MuZero training loss", xlabel="Training games", ylabel="Training loss")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(output / "training_loss.png", dpi=180)
    fig.savefig(output / "training_loss.svg")
    plt.close(fig)
    print(f"Saved {len(rows)} checkpoint loss samples to {output}")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("--output-dir", default="evaluations")
    args = parser.parse_args()
    plot_training_loss(args.run_dir, args.output_dir)
