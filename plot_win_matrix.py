"""Build a measured win matrix for the best checkpoint and its 3500-game peer."""

from contextlib import ExitStack
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate import load_checkpoint, play_matches
from muzero.game import load_go_game
from muzero.gnugo import GNUGoPlayer


def main():
    candidates = []
    for path in Path("evaluations").rglob("ratings.csv"):
        with path.open(newline="", encoding="utf-8") as file:
            candidates.extend((float(row["elo"]), row, path.parent)
                              for row in csv.DictReader(file) if row.get("policy") == "muzero_mcts")
    elo, best, output = max(candidates, key=lambda entry: entry[0])
    config = json.loads((output / "config.json").read_text())
    parameters = config["parameters"]
    checkpoint = best["checkpoint"]
    with (output / "ratings.csv").open(newline="", encoding="utf-8") as file:
        peers = [row for row in csv.DictReader(file)
                 if row.get("policy") == "muzero_mcts" and row["checkpoint"] != checkpoint]
    peer = min(peers, key=lambda row: abs(int(row["training_games"]) - 3500))
    peer_checkpoint = peer["checkpoint"]
    allowed = {"random", "gnugo", checkpoint, peer_checkpoint}
    matches = [json.loads(line) for line in (output / "matches.jsonl").read_text().splitlines()]
    matches = [match for match in matches if match["black"] in allowed and match["white"] in allowed]
    openings = json.loads((output / "openings.json").read_text())
    game = load_go_game(config["game"]["komi"])
    reference_file = output / "win_matrix_reference_matches.jsonl"
    if reference_file.exists():
        reference_matches = [json.loads(line) for line in reference_file.read_text().splitlines()]
    else:
        # These reference matches were omitted from fixed-baseline evaluation.
        schedule = [(i, opening, black) for i, opening in enumerate(openings) for black in (True, False)]
        reference_matches = []
        with ExitStack() as resources:
            engines = [resources.enter_context(GNUGoPlayer(
                parameters["gnugo_executable"], parameters["gnugo_level"],
                output / f"win_matrix_gnugo_{i + 1}.log", timeout=parameters["gnugo_timeout"]))
                for i in range(min(10, len(schedule)))]
            with reference_file.open("w", encoding="utf-8") as file:
                for first in range(0, len(schedule), len(engines)):
                    group = schedule[first:first + len(engines)]
                    specs = [(engines[slot] if black else None, None if black else engines[slot],
                              opening, parameters["seed"] + i)
                             for slot, (i, opening, black) in enumerate(group)]
                    results = play_matches(specs, game, 1, torch.device("cpu"))
                    for (i, opening, black), result in zip(group, results):
                        result.update(black="gnugo" if black else "random",
                                      white="random" if black else "gnugo", opening_id=i)
                        reference_matches.append(result)
                        file.write(json.dumps(result) + "\n")
                        file.flush()
                    print(f"Reference matches: {len(reference_matches)}/{len(schedule)}", flush=True)
    matches += reference_matches
    head_to_head = output / "win_matrix_muzero_matches.jsonl"
    if head_to_head.exists():
        model_matches = [json.loads(line) for line in head_to_head.read_text().splitlines()]
    else:
        device = torch.device(parameters["device"])
        model_a, _ = load_checkpoint(Path(checkpoint), device)
        model_b, _ = load_checkpoint(Path(peer_checkpoint), device)
        schedule = [(i, opening, swapped) for i, opening in enumerate(openings) for swapped in (False, True)]
        model_matches = []
        print(f"Playing {len(schedule)} MuZero head-to-head games at {parameters['simulations']} simulations per move...", flush=True)
        for first in range(0, len(schedule), 10):
            group = schedule[first:first + 10]
            specs = [(model_b if swapped else model_a, model_a if swapped else model_b,
                      opening, parameters["seed"] + i) for i, opening, swapped in group]
            results = play_matches(specs, game, parameters["simulations"], device)
            for (i, opening, swapped), result in zip(group, results):
                result.update(black=peer_checkpoint if swapped else checkpoint,
                              white=checkpoint if swapped else peer_checkpoint, opening_id=i)
                model_matches.append(result)
            print(f"MuZero head-to-head: {len(model_matches)}/{len(schedule)}", flush=True)
        temporary = head_to_head.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(match) + "\n" for match in model_matches), encoding="utf-8")
        temporary.replace(head_to_head)
        del model_a, model_b
    matches += model_matches
    names = ["Random", "MuZero 3000", "MuZero 3500", "GNU Go"]
    player_names = {"random": "Random", checkpoint: "MuZero 3000",
                    peer_checkpoint: "MuZero 3500", "gnugo": "GNU Go"}
    cells = []
    matrix = np.full((len(names), len(names)), np.nan)
    for i, player in enumerate(names):
        for j, opponent in enumerate(names):
            if i == j:
                continue
            results = []
            for match in matches:
                black, white = player_names[match["black"]], player_names[match["white"]]
                if (black, white) == (player, opponent):
                    results.append(match["black_score"])
                elif (white, black) == (player, opponent):
                    results.append(1 - match["black_score"])
            wins, draws, losses = results.count(1.0), results.count(0.5), results.count(0.0)
            matrix[i, j] = 100 * wins / len(results)
            cells.append({"player": player, "opponent": opponent, "games": len(results),
                          "wins": wins, "draws": draws, "losses": losses,
                          "win_percentage": matrix[i, j]})
    data = {"checkpoint": checkpoint, "training_games": int(best["training_games"]),
            "checkpoints": [{"label": "MuZero 3000", **best}, {"label": "MuZero 3500", **peer}],
            "elo": elo, "source_tournament": str(output.resolve()), "players": names,
            "definition": "Row wins / games against column opponent; draws count as no win",
            "cells": cells, "matches": matches}
    (output / "win_percentages.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    with (output / "win_percentages.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    cmap = plt.colormaps["Blues"].copy()
    cmap.set_bad("#f0f2f4")
    image = ax.imshow(matrix, vmin=0, vmax=100, cmap=cmap)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(names)), names)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(length=0, labelsize=13)
    ax.set(xlabel="Opponent", ylabel="Player")
    fig.suptitle("Head-to-head win percentages", fontsize=20, fontweight="bold")
    for i in range(len(names)):
        for j in range(len(names)):
            if i == j:
                ax.text(j, i, "—", ha="center", va="center", color="#6b7280", fontsize=27)
                continue
            color = "white" if matrix[i, j] >= 60 else "#182636"
            ax.text(j, i, f"{matrix[i, j]:.0f}%", ha="center", va="center", color=color, fontsize=27, fontweight="bold")
    fig.colorbar(image, ax=ax, label="Win percentage", shrink=0.8)
    fig.savefig(output / "win_percentages.png", dpi=180)
    fig.savefig(output / "win_percentages.svg")
    plt.close(fig)
    print(json.dumps({"checkpoint": checkpoint, "elo": elo, "cells": cells}, indent=2))
    print(f"Saved matrix and data to {output}")


if __name__ == "__main__":
    main()
