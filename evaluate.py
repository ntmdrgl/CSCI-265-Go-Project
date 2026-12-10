"""Compare frozen 9x9 Go checkpoints in a color-balanced Elo tournament.

Examples:
    python evaluate.py checkpoints/RUN/game_001000.pt --games-per-pair 20 --simulations 128

A uniformly random legal-move player anchors the local rating scale at 0 Elo.
Up to five evenly spaced checkpoints, ending at the supplied file, play GNU Go,
random, and each other. Compare tournaments using the same rules, openings,
and search budget.
"""

import argparse
import csv
from datetime import datetime, timedelta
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
import torch
import torch.nn.functional as F

from models.muzero import DynamicsNetwork, PredictionNetwork, RepresentationNetwork
from muzero.game import DEFAULT_KOMI, load_go_game
from muzero.gnugo import GNUGoPlayer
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
        "training_komi": config.get("komi", 7.5),
        "blocks": config["blocks"],
        "channels": config["channels"],
        "policy": "muzero_mcts",
    }
    return networks, metadata


def load_player(name, device, gnugo):
    if name in ("random", "gnugo"):
        return (None if name == "random" else gnugo), {
            "checkpoint": name,
            "sha256": None if name == "random" else gnugo.metadata["executable_sha256"],
            "training_games": None,
            "training_steps": None,
            "training_loss": None,
            "training_komi": None,
            "blocks": None,
            "channels": None,
            "policy": "uniform_legal_including_pass" if name == "random" else "gnugo_gtp",
            "gnugo_level": gnugo.metadata["level"] if name == "gnugo" else None,
        }
    networks, metadata = load_checkpoint(Path(name), device)
    metadata["gnugo_level"] = None
    return networks, metadata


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
    states, actions = [state.clone()], []
    players = [black, white]
    engines = [player for player in players if isinstance(player, GNUGoPlayer)]
    for engine in engines:
        engine.reset(game, seed)

    def apply_action(action, generated_by=None):
        for engine in engines:
            # GTP genmove already applied the engine's own move.
            if engine is not generated_by:
                engine.play(state, action)
        state.apply_action(action)
        states.append(state.clone())
        actions.append(action)

    for action in opening:
        apply_action(action)

    returns = None
    while not state.is_terminal():
        networks = players[state.current_player()]
        if networks is None:
            # No network or search: every legal move, including pass, is equally likely.
            action = random_rng.choice(state.legal_actions())
        elif isinstance(networks, GNUGoPlayer):
            action = networks.choose_action(state)
            if action == "resign":
                returns = [1.0, 1.0]
                returns[state.current_player()] = -1.0
                break
        else:
            action, _ = search(networks, states, simulations, device, rng, explore=False)
        apply_action(action, generated_by=networks)

    resigned = returns is not None
    returns = returns if resigned else state.returns()
    return {
        "seed": seed,
        "black_score": (returns[0] + 1) / 2,
        "winner": "black" if returns[0] > 0 else "white" if returns[0] < 0 else "draw",
        "returns": returns,
        "moves": len(actions),
        "actions": actions,
        "resignation": resigned,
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
    """Save the complete plot data alongside the PNG/SVG for future restyling."""
    plot_data = {
        "format_version": 1,
        "mock": mock,
        "x_field": "training_steps",
        "x_label": "Training steps (optimizer updates)",
        "y_field": "elo",
        "y_label": "Estimated Elo relative to random",
        "interval_fields": ["elo_low", "elo_high"],
        "interval_description": "Approximate 95% Laplace rating intervals; games treated as independent",
        "reference": {"checkpoint": "random", "elo": 0},
        "ratings": ratings,
    }
    (output / "elo_vs_training_steps.json").write_text(
        json.dumps(plot_data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    runs = {}
    for row in ratings:
        if row["training_steps"] is not None:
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
    for row in ratings:
        if row["checkpoint"] == "gnugo":
            ax.axhline(row["elo"], color="tab:orange", linestyle=":",
                       label=f"GNU Go (level {row['gnugo_level']})")
    fig.suptitle("MuZero Elo vs training steps", fontsize=16, fontweight="bold")
    ax.set_title("MOCK DATA — example only" if mock else "Error bars: approximate 95% rating intervals", fontsize=10)
    ax.set_xlabel(plot_data["x_label"])
    ax.set_ylabel(plot_data["y_label"])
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


def select_checkpoints(last_checkpoint):
    """Take up to five evenly spaced entries, including both ends, in game order."""
    last = Path(last_checkpoint).resolve()
    if (not last.is_file() or not last.name.startswith("game_") or last.suffix != ".pt"
            or not last.stem.removeprefix("game_").isdigit()):
        raise ValueError("Provide the last checkpoint file to evaluate: RUN/game_XXXXXX.pt")
    last_game = int(last.stem.removeprefix("game_"))
    paths = sorted(
        (path for path in last.parent.glob("game_*.pt")
         if path.is_file() and path.stem.removeprefix("game_").isdigit()
         and int(path.stem.removeprefix("game_")) <= last_game),
        key=lambda path: int(path.stem.removeprefix("game_")),
    )
    if len(paths) <= 5:
        return paths
    return [paths[round(i * (len(paths) - 1) / 4)] for i in range(5)]


def evaluate(args):
    run_started = time.perf_counter()
    paths = select_checkpoints(args.last_checkpoint)
    participants = ["random", "gnugo"] + [str(path) for path in paths]

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    started_at = datetime.now().astimezone()
    run_names = {path.parent.name for path in paths}
    run_name = next(iter(run_names)) if len(run_names) == 1 else "comparison"
    output = Path(args.output_dir) / run_name / started_at.strftime("tournament_%Y-%m-%d_%H-%M-%S_%f")
    output.mkdir(parents=True)
    komi = getattr(args, "komi", DEFAULT_KOMI)
    game = load_go_game(komi)
    openings = make_openings(game, args.games_per_pair // 2, args.opening_moves, args.seed)
    config = {
        "started_at": started_at.isoformat(),
        "run": run_name,
        "parameters": vars(args),
        "checkpoints": [str(path) for path in paths],
        "reference": "random",
        "reference_elo": 0,
        "random_policy": "uniform_legal_including_pass",
        "game": {"engine": "OpenSpiel", "board_size": 9, "komi": komi},
        "root_noise": False,
        "temperature": 0,
        "elo_prior_sd": 400,
        "interval_method": "Approximate 95% Laplace intervals; games treated as independent",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output / "openings.json").write_text(json.dumps(openings, indent=2) + "\n", encoding="utf-8")
    print(f"Results folder: {output}", flush=True)
    print(f"Selected {len(paths)} checkpoints: {', '.join(path.name for path in paths)}", flush=True)

    matches, metadata = [], {}
    match_seconds = 0.0
    total = len(participants) * (len(participants) - 1) // 2 * args.games_per_pair
    with (
        GNUGoPlayer(args.gnugo_executable, args.gnugo_level, output / "gnugo.log",
                    timeout=args.gnugo_timeout) as gnugo,
        (output / "matches.jsonl").open("w", encoding="utf-8") as file,
    ):
        (output / "gnugo.json").write_text(
            json.dumps(gnugo.metadata, indent=2) + "\n", encoding="utf-8")
        for a, b in combinations(participants, 2):
            # Keep only this pair's networks on the device.
            model_a, metadata[a] = load_player(a, device, gnugo)
            model_b, metadata[b] = load_player(b, device, gnugo)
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
                    match_seconds += result["seconds"]
                    average_time = match_seconds / len(matches)
                    eta = timedelta(seconds=round(average_time * (total - len(matches))))
                    total_time = timedelta(seconds=int(time.perf_counter() - run_started))
                    file.write(json.dumps(result) + "\n")
                    file.flush()
                    black_label = black if black in ("random", "gnugo") else f"{Path(black).parent.name}/{Path(black).name}"
                    white_label = white if white in ("random", "gnugo") else f"{Path(white).parent.name}/{Path(white).name}"
                    print(
                        f"Match {len(matches)}/{total}: black={black_label}, "
                        f"white={white_label}, winner={result['winner']}, "
                        f"moves={result['moves']}, time={result['seconds']:.1f}s, "
                        f"total_time={total_time}, eta={eta}",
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
    local_gnugo = Path(__file__).resolve().parent / "gnugo-3.8" / "gnugo.exe"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("last_checkpoint", help="Last checkpoint file; select up to 5 evenly spaced files from its run")
    parser.add_argument("--games-per-pair", type=int, default=10, help="Even number, with colors swapped per opening")
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--opening-moves", type=int, default=4, help="Random legal opening moves, from 0 to 20")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    parser.add_argument("--output-dir", default="evaluations")
    parser.add_argument("--gnugo-executable", default=str(local_gnugo) if local_gnugo.is_file() else "gnugo",
                        help="GNU Go executable (defaults to gnugo-3.8/gnugo.exe, then PATH)")
    parser.add_argument("--gnugo-level", type=int, default=10, help="Fixed GNU Go level for every match (1 to 10)")
    parser.add_argument("--gnugo-timeout", type=float, default=120, help="GTP response timeout in seconds")
    args = parser.parse_args()
    if args.games_per_pair < 2 or args.games_per_pair % 2:
        parser.error("games-per-pair must be a positive even number")
    if args.simulations < 1:
        parser.error("simulations must be positive")
    if not 0 <= args.opening_moves <= 20:
        parser.error("opening-moves must be between 0 and 20")
    if not 1 <= args.gnugo_level <= 10:
        parser.error("gnugo-level must be between 1 and 10")
    if args.gnugo_timeout <= 0:
        parser.error("gnugo-timeout must be positive")
    evaluate(args)


if __name__ == "__main__":
    main()
