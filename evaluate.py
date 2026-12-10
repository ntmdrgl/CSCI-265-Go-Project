"""Compare frozen 9x9 Go checkpoints in a color-balanced Elo tournament.

Examples:
    python evaluate.py checkpoints/RUN/game_000050.pt checkpoints/RUN/game_001000.pt
    python evaluate.py checkpoints/RUN --games-per-pair 20 --simulations 128

A uniformly random legal-move player anchors the local rating scale at 0 Elo.
Every checkpoint plays the random player and all other checkpoints. Compare
tournaments using the same rules, openings, and search budget.
"""

import argparse
import csv
from datetime import datetime
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pyspiel
import torch
import torch.nn.functional as F

from models.muzero import DynamicsNetwork, PredictionNetwork, RepresentationNetwork
from train import search


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    networks = torch.nn.ModuleDict({
        "representation": RepresentationNetwork(
            num_blocks=config["blocks"], num_channels=config["channels"]),
        "dynamics": DynamicsNetwork(
            num_blocks=config["blocks"], num_channels=config["channels"]),
        "prediction": PredictionNetwork(),
    })
    # Loading saved weights also initializes the lazy prediction layers.
    networks.load_state_dict(checkpoint["networks"])
    networks = networks.to(device).eval()
    networks.requires_grad_(False)
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    metadata = {
        "checkpoint": str(path),
        "sha256": digest,
        "training_games": checkpoint["games_played"],
        "training_steps": checkpoint["training_steps"],
        "training_loss": checkpoint.get("training_loss"),
        "blocks": config["blocks"],
        "channels": config["channels"],
        "policy": "muzero_mcts",
    }
    return networks, metadata


def load_player(name, device):
    if name == "random":
        return None, {
            "checkpoint": "random",
            "sha256": None,
            "training_games": None,
            "training_steps": None,
            "training_loss": None,
            "blocks": None,
            "channels": None,
            "policy": "uniform_legal_including_pass",
        }
    return load_checkpoint(Path(name), device)


def make_openings(game, count, opening_moves, seed):
    """Generate one shared set of short legal openings, excluding pass."""
    rng = random.Random(seed)
    openings = []
    for _ in range(count):
        state = game.new_initial_state()
        actions = []
        for _ in range(opening_moves):
            action = rng.choice([a for a in state.legal_actions() if a != 81])
            actions.append(action)
            state.apply_action(action)
        openings.append(actions)
    return openings


@torch.no_grad()
def play_match(black, white, game, opening, simulations, device, seed):
    started = time.perf_counter()
    rng = random.Random(seed)
    random_rng = random.Random(seed)
    state = game.new_initial_state()
    states, actions = [state.clone()], list(opening)
    for action in opening:
        state.apply_action(action)
        states.append(state.clone())

    players = [black, white]
    while not state.is_terminal():
        networks = players[state.current_player()]
        if networks is None:
            # No network or search: every legal move, including pass, is equally likely.
            action = random_rng.choice(state.legal_actions())
        else:
            action, _ = search(networks, states, simulations, device, rng, explore=False)
        state.apply_action(action)
        states.append(state.clone())
        actions.append(action)

    returns = state.returns()
    return {
        "seed": seed,
        "black_score": (returns[0] + 1) / 2,
        "winner": "black" if returns[0] > 0 else "white" if returns[0] < 0 else "draw",
        "returns": returns,
        "moves": len(actions),
        "actions": actions,
        "seconds": time.perf_counter() - started,
    }


def estimate_elo(checkpoints, matches, prior_elo_sd=400):
    """Fit regularized logistic Elo, with the first participant fixed at zero.

    A weak Gaussian prior keeps all-win/all-loss estimates finite. Draws count
    as half a win. Intervals use the inverse Hessian (Laplace approximation),
    conditional on the fixed reference and treating games as independent.
    This is a simple rating fit, not a full implementation of BayesElo.
    """
    index = {path: i for i, path in enumerate(checkpoints)}
    black = torch.tensor([index[m["black"]] for m in matches])
    white = torch.tensor([index[m["white"]] for m in matches])
    scores = torch.tensor([m["black_score"] for m in matches], dtype=torch.float64)
    elo_scale = 400 / math.log(10)
    strengths = torch.zeros(len(checkpoints) - 1, dtype=torch.float64, requires_grad=True)

    def objective(free_strengths):
        ratings = torch.cat([free_strengths.new_zeros(1), free_strengths])
        logits = ratings[black] - ratings[white]
        match_loss = (F.softplus(logits) - scores * logits).sum()
        prior_loss = 0.5 * (free_strengths * elo_scale / prior_elo_sd).square().sum()
        return match_loss + prior_loss

    optimizer = torch.optim.LBFGS(
        [strengths], max_iter=100, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = objective(strengths)
        loss.backward()
        return loss

    optimizer.step(closure)
    hessian = torch.autograd.functional.hessian(objective, strengths.detach())
    standard_errors = torch.linalg.inv(hessian).diagonal().sqrt() * elo_scale
    ratings = [0.0] + (strengths.detach() * elo_scale).tolist()
    errors = [0.0] + standard_errors.tolist()

    rows = []
    for path, elo, error in zip(checkpoints, ratings, errors):
        results = [
            m["black_score"] if m["black"] == path else 1 - m["black_score"]
            for m in matches if path in (m["black"], m["white"])
        ]
        rows.append({
            "checkpoint": path,
            "elo": elo,
            "elo_low": elo - 1.96 * error,
            "elo_high": elo + 1.96 * error,
            "games": len(results),
            "wins": results.count(1.0),
            "draws": results.count(0.5),
            "losses": results.count(0.0),
            "score": sum(results) / len(results),
        })
    return sorted(rows, key=lambda row: row["elo"], reverse=True)


def plot_elo(ratings, output, *, mock=False):
    """Plot checkpoints by training update count, keeping random as a baseline."""
    runs = {}
    for row in ratings:
        if row["checkpoint"] != "random":
            run = str(Path(row["checkpoint"]).parent)
            runs.setdefault(run, []).append(row)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for run, rows in runs.items():
        rows = sorted(rows, key=lambda row: row["training_steps"])
        steps = [row["training_steps"] for row in rows]
        elo = [row["elo"] for row in rows]
        errors = [
            [row["elo"] - row["elo_low"] for row in rows],
            [row["elo_high"] - row["elo"] for row in rows],
        ]
        ax.errorbar(steps, elo, yerr=errors, fmt="o-", capsize=4,
                    linewidth=2, markersize=5, label=Path(run).name)

    ax.axhline(0, color="gray", linestyle="--", linewidth=1.2, label="Random policy (0 Elo)")
    fig.suptitle("MuZero Elo vs training steps", fontsize=16, fontweight="bold")
    ax.set_title("MOCK DATA — example only" if mock else "Error bars: approximate 95% rating intervals", fontsize=10)
    ax.set_xlabel("Training steps (optimizer updates)")
    ax.set_ylabel("Estimated Elo relative to random")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.ticklabel_format(axis="x", style="plain", useOffset=False)
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    path = output / "elo_vs_training_steps.png"
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)
    return path


def evaluate(args):
    paths = []
    for name in args.checkpoints:
        path = Path(name).resolve()
        paths.extend(sorted(path.glob("game_*.pt")) if path.is_dir() else [path])
    paths = list(dict.fromkeys(paths))
    if not paths:
        raise ValueError("Provide at least one checkpoint")
    participants = ["random"] + [str(path) for path in paths]

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    started_at = datetime.now().astimezone()
    run_names = {path.parent.name for path in paths}
    run_name = next(iter(run_names)) if len(run_names) == 1 else "comparison"
    output = Path(args.output_dir) / run_name / started_at.strftime("tournament_%Y-%m-%d_%H-%M-%S_%f")
    output.mkdir(parents=True)
    game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
    openings = make_openings(game, args.games_per_pair // 2, args.opening_moves, args.seed)
    config = {
        "started_at": started_at.isoformat(),
        "run": run_name,
        "parameters": vars(args),
        "checkpoints": [str(path) for path in paths],
        "reference": "random",
        "reference_elo": 0,
        "random_policy": "uniform_legal_including_pass",
        "game": {"board_size": 9, "komi": 7.5},
        "root_noise": False,
        "temperature": 0,
        "elo_prior_sd": 400,
        "interval_method": "Approximate 95% Laplace intervals; games treated as independent",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output / "openings.json").write_text(json.dumps(openings, indent=2) + "\n", encoding="utf-8")
    print(f"Results folder: {output}", flush=True)

    matches, metadata = [], {}
    total = len(participants) * (len(participants) - 1) // 2 * args.games_per_pair
    with (output / "matches.jsonl").open("w", encoding="utf-8") as file:
        for a, b in combinations(participants, 2):
            # Keep only this pair's networks on the device.
            model_a, metadata[a] = load_player(a, device)
            model_b, metadata[b] = load_player(b, device)
            (output / "checkpoints.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            for opening_id, opening in enumerate(openings):
                for swapped in (False, True):
                    black, white = (b, a) if swapped else (a, b)
                    black_model, white_model = (model_b, model_a) if swapped else (model_a, model_b)
                    # Use the same search seed for both games of an opening pair.
                    result = play_match(
                        black_model, white_model, game, opening, args.simulations,
                        device, args.seed + opening_id)
                    result.update(black=black, white=white, opening_id=opening_id)
                    matches.append(result)
                    file.write(json.dumps(result) + "\n")
                    file.flush()
                    black_label = "random" if black == "random" else f"{Path(black).parent.name}/{Path(black).name}"
                    white_label = "random" if white == "random" else f"{Path(white).parent.name}/{Path(white).name}"
                    print(
                        f"Match {len(matches)}/{total}: black={black_label}, "
                        f"white={white_label}, winner={result['winner']}, "
                        f"moves={result['moves']}, time={result['seconds']:.1f}s",
                        flush=True,
                    )
            del model_a, model_b, black_model, white_model

    ratings = estimate_elo(participants, matches)
    for row in ratings:
        row.update(metadata[row["checkpoint"]])
    with (output / "ratings.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(ratings[0]))
        writer.writeheader()
        writer.writerows(ratings)
    plot_elo(ratings, output)
    for row in ratings:
        print(f"{row['elo']:+.0f} Elo: {row['checkpoint']} ({row['wins']}W/{row['draws']}D/{row['losses']}L)")
    print(f"Saved matches and ratings to {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="Checkpoint files or folders containing game_*.pt")
    parser.add_argument("--games-per-pair", type=int, default=20, help="Even number, with colors swapped per opening")
    parser.add_argument("--simulations", type=int, default=128)
    parser.add_argument("--opening-moves", type=int, default=4, help="Random legal opening moves, from 0 to 20")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default="evaluations")
    args = parser.parse_args()
    if args.games_per_pair < 2 or args.games_per_pair % 2:
        parser.error("games-per-pair must be a positive even number")
    if args.simulations < 1:
        parser.error("simulations must be positive")
    if not 0 <= args.opening_moves <= 20:
        parser.error("opening-moves must be between 0 and 20")
    evaluate(args)


if __name__ == "__main__":
    main()
