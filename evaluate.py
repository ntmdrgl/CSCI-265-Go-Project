"""Rate a run's checkpoints against random (0 Elo) and GNU Go (431 Elo).

python evaluate.py checkpoints/RUN --checkpoint-interval 500
The first and last checkpoints are always included.
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import datetime, timedelta
import hashlib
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
from train import batched_search


FIXED_RATINGS = {"random": 0.0, "gnugo": 431.0}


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


class EvaluationGame:
    """Independent board, random streams, and engine state for one match."""

    def __init__(self, black, white, game, opening, seed):
        self.started = time.perf_counter()
        self.seed = seed
        self.rng = random.Random(seed)
        self.random_rng = random.Random(seed)
        self.players = (black, white)
        self.state = game.new_initial_state()
        self.states, self.actions = [self.state.clone()], []
        self.engines = [player for player in self.players if isinstance(player, GNUGoPlayer)]
        self.result = None
        for engine in self.engines:
            engine.reset(game, seed)
        for action in opening:
            self.apply_action(action)

    def apply_action(self, action, generated_by=None):
        for engine in self.engines:
            # Cleanup move generation already applied the engine's own move.
            if engine is not generated_by:
                engine.play(self.state, action)
        self.state.apply_action(action)
        self.states.append(self.state.clone())
        self.actions.append(action)

    def finish(self, returns, resigned=False):
        self.result = {
            "seed": self.seed, "black_score": (returns[0] + 1) / 2,
            "winner": "black" if returns[0] > 0 else "white" if returns[0] < 0 else "draw",
            "returns": returns, "moves": len(self.actions), "actions": self.actions,
            "resignation": resigned, "seconds": time.perf_counter() - self.started,
        }


@torch.inference_mode()
def play_matches(specs, game, simulations, device):
    """Batch MuZero trees; run independent GNU Go processes concurrently.

    Each spec is (black player, white player, opening, seed). GNU Go players
    must be distinct instances for each match because their boards are mutable.
    """
    games = [EvaluationGame(black, white, game, opening, seed)
             for black, white, opening, seed in specs]
    with ThreadPoolExecutor(max_workers=len(games)) as workers:
        while any(match.result is None for match in games):
            choices, futures, network_groups = {}, {}, {}
            for i, match in enumerate(games):
                if match.result is not None:
                    continue
                if match.state.is_terminal():
                    match.finish(match.state.returns())
                    continue
                player = match.players[match.state.current_player()]
                if player is None:
                    choices[i] = match.random_rng.choice(match.state.legal_actions())
                elif isinstance(player, GNUGoPlayer):
                    futures[i] = workers.submit(player.choose_action, match.state)
                else:
                    network_groups.setdefault(id(player), (player, []))[1].append(i)
            # Only the main thread touches CUDA; GNU Go searches can run meanwhile.
            for networks, indices in network_groups.values():
                results = batched_search(networks, [games[i].states for i in indices], simulations,
                                         device, [games[i].rng for i in indices], explore=False)
                choices.update((i, action) for i, (action, _) in zip(indices, results))
            choices.update((i, future.result()) for i, future in futures.items())
            for i, action in choices.items():
                match = games[i]
                if action == "resign":
                    returns = [1.0, 1.0]
                    returns[match.state.current_player()] = -1.0
                    match.finish(returns, resigned=True)
                    continue
                match.apply_action(action, match.players[match.state.current_player()])
                if match.state.is_terminal():
                    match.finish(match.state.returns())
    return [match.result for match in games]


def play_match(black, white, game, opening, simulations, device, seed):
    return play_matches([(black, white, opening, seed)], game, simulations, device)[0]


def estimate_elo(checkpoints, matches, prior_elo_sd=400, fixed_ratings=None):
    """Fit regularized logistic Elo with fixed reference ratings.

    A weak Gaussian prior keeps all-win/all-loss estimates finite. Draws count
    as half a win. Intervals use the inverse Hessian (Laplace approximation),
    Default: first participant fixed at zero. Intervals are conditional on the
    fixed references and treat games as independent; baseline uncertainty is excluded.
    This is a simple rating fit, not a full implementation of BayesElo.
    """
    fixed_ratings = fixed_ratings if fixed_ratings is not None else {checkpoints[0]: 0.0}
    free = {path: i for i, path in enumerate(p for p in checkpoints if p not in fixed_ratings)}
    index = {path: i for i, path in enumerate(checkpoints)}
    black = torch.tensor([index[m["black"]] for m in matches])
    white = torch.tensor([index[m["white"]] for m in matches])
    scores = torch.tensor([m["black_score"] for m in matches], dtype=torch.float64)
    elo_scale = 400 / math.log(10)
    strengths = torch.zeros(len(free), dtype=torch.float64, requires_grad=True)

    def objective(free_strengths):
        ratings = torch.stack([
            free_strengths[free[path]] if path in free
            else free_strengths.new_tensor(fixed_ratings[path] / elo_scale)
            for path in checkpoints
        ])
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
    ratings = [strengths[free[path]].detach().item() * elo_scale if path in free
               else fixed_ratings[path] for path in checkpoints]
    errors = [standard_errors[free[path]].item() if path in free else 0.0 for path in checkpoints]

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
        "interval_description": "Approximate 95% Laplace intervals conditional on fixed reference ratings",
        "reference": {"checkpoint": "random", "elo": 0},
        "fixed_ratings": {row["checkpoint"]: row["elo"] for row in ratings
                          if row.get("rating_fixed", row["checkpoint"] == "random")},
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


def select_checkpoints(run_dir, interval=500):
    """Select nearest saves to interval marks, plus both ends; ties prefer earlier saves."""
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_dir():
        raise ValueError("Provide the exact path to a training run directory")
    if interval < 1:
        raise ValueError("checkpoint-interval must be positive")
    paths = sorted(
        (path for path in run_dir.glob("game_*.pt")
         if path.is_file() and path.stem.removeprefix("game_").isdigit()),
        key=lambda path: int(path.stem.removeprefix("game_")),
    )
    if not paths:
        raise ValueError("Run directory contains no game_*.pt checkpoints")
    game_number = lambda path: int(path.stem.removeprefix("game_"))
    selected = {paths[0], paths[-1]}
    first_mark = (game_number(paths[0]) // interval + 1) * interval
    for target in range(first_mark, game_number(paths[-1]), interval):
        selected.add(min(paths, key=lambda path: abs(game_number(path) - target)))
    return sorted(selected, key=game_number)


def evaluate(args):
    run_started = time.perf_counter()
    fixed_ratings = FIXED_RATINGS.copy()
    paths = select_checkpoints(args.run_dir, args.checkpoint_interval)
    participants = ["random", "gnugo"] + [str(path) for path in paths]

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    started_at = datetime.now().astimezone()
    run_name = paths[0].parent.name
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
        "fixed_ratings": fixed_ratings,
        "reference_rating_source": "Assigned constants",
        "random_policy": "uniform_legal_including_pass",
        "game": {"engine": "OpenSpiel", "board_size": 9, "komi": komi},
        "root_noise": False,
        "temperature": 0,
        "elo_prior_sd": 400,
        "interval_method": "Approximate 95% Laplace intervals conditional on fixed references",
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (output / "openings.json").write_text(json.dumps(openings, indent=2) + "\n", encoding="utf-8")
    print(f"Results folder: {output}", flush=True)
    print(f"Selected {len(paths)} checkpoints: {', '.join(path.name for path in paths)}", flush=True)

    matches, metadata = [], {}
    match_seconds = 0.0
    total = len(paths) * 2 * args.games_per_pair
    with (
        ExitStack() as resources,
        GNUGoPlayer(args.gnugo_executable, args.gnugo_level, output / "gnugo.log",
                    timeout=args.gnugo_timeout) as gnugo,
        (output / "matches.jsonl").open("w", encoding="utf-8") as file,
    ):
        (output / "gnugo.json").write_text(
            json.dumps(gnugo.metadata, indent=2) + "\n", encoding="utf-8")
        engines = [gnugo]
        current_checkpoint = None
        for a, b in ((str(path), reference) for path in paths for reference in ("random", "gnugo")):
            if a != current_checkpoint:
                if current_checkpoint is not None:
                    del model_a
                model_a, metadata[a] = load_player(a, device, gnugo)
                current_checkpoint = a
            model_b, metadata[b] = load_player(b, device, gnugo)
            (output / "checkpoints.json").write_text(
                json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            if b == "gnugo":
                while len(engines) < min(args.parallel_games, args.games_per_pair):
                    engines.append(resources.enter_context(GNUGoPlayer(
                        args.gnugo_executable, args.gnugo_level,
                        output / f"gnugo_{len(engines) + 1}.log", timeout=args.gnugo_timeout)))
            schedule = [(opening_id, opening, swapped)
                        for opening_id, opening in enumerate(openings) for swapped in (False, True)]
            for first in range(0, len(schedule), args.parallel_games):
                group = schedule[first:first + args.parallel_games]
                specs = []
                for slot, (opening_id, opening, swapped) in enumerate(group):
                    opponent = engines[slot] if b == "gnugo" else None
                    black_model, white_model = (opponent, model_a) if swapped else (model_a, opponent)
                    specs.append((black_model, white_model, opening, args.seed + opening_id))
                started = time.perf_counter()
                results = play_matches(specs, game, args.simulations, device)
                match_seconds += time.perf_counter() - started
                # Use group wall time, not the sum of overlapping game durations.
                average_time = match_seconds / (len(matches) + len(results))
                for (opening_id, opening, swapped), result in zip(group, results):
                    black, white = (b, a) if swapped else (a, b)
                    result.update(black=black, white=white, opening_id=opening_id)
                    matches.append(result)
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
            del model_b, black_model, white_model

    ratings = estimate_elo(participants, matches, fixed_ratings=fixed_ratings)
    for row in ratings:
        row.update(metadata[row["checkpoint"]])
        row["rating_fixed"] = row["checkpoint"] in fixed_ratings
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
    parser.add_argument("run_dir", help="Exact path to a training run directory")
    parser.add_argument("--checkpoint-interval", type=int, default=500,
                        help="Approximate spacing between evaluated checkpoints, in games")
    parser.add_argument("--games-per-pair", type=int, default=10, help="Even number, with colors swapped per opening")
    parser.add_argument("--parallel-games", type=int, default=10, help="Concurrent evaluation games")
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
    if args.parallel_games < 1:
        parser.error("parallel-games must be positive")
    if args.checkpoint_interval < 1:
        parser.error("checkpoint-interval must be positive")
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
