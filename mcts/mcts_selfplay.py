"""Visualize frozen MuZero self-play in the same SVG layout as mcts_visualize.

python -m mcts.mcts_selfplay --moves 3 --simulations 800 --iterations 4
python -m mcts.mcts_selfplay --start-move 20 --moves 3
python mcts/mcts_selfplay.py checkpoints/RUN/game_002800.pt --moves 3
"""

import argparse
from pathlib import Path
import random
import sys

# Support both direct script execution and python -m from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from evaluate import load_checkpoint
from mcts.mcts_visualize import visualize as render_search
from muzero.game import load_go_game
from train import search, search_score

DEFAULT_OUTPUT = Path(__file__).with_suffix(".svg")


def resolve_checkpoint(checkpoint=None):
    if checkpoint is not None:
        path = Path(checkpoint)
        if not path.is_file():
            raise ValueError(f"Checkpoint not found: {path}")
        return path
    matches = sorted((PROJECT_ROOT / "checkpoints").glob("**/game_002800.pt"))
    if len(matches) != 1:
        raise ValueError("Pass a checkpoint path: expected exactly one game_002800.pt "
                         f"under checkpoints, found {len(matches)}")
    return matches[0]


def visualize(checkpoint=None, *, moves=1, simulations=800, iterations=4,
              seed=0, output=DEFAULT_OUTPUT, device=None, komi=None, start_move=1):
    if moves < 1 or start_move < 1 or simulations < 1 or not 1 <= iterations <= 12:
        raise ValueError("moves, start-move and simulations must be positive; iterations must be 1..12")
    checkpoint = resolve_checkpoint(checkpoint)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    networks, metadata = load_checkpoint(checkpoint, device)
    komi = metadata["training_komi"] if komi is None else komi
    history = []

    def run(state, *, simulations, rng, on_initialization, on_selection,
            on_iteration, **unused):
        history.append(state.clone())
        final = {}

        def initialized(index, root, value, priors):
            final["root"] = root
            on_initialization(root, {"value": value, "priors": priors})

        def iteration(index, number, root, path, value):
            # Reconstruct a board for explanation only. Search itself uses
            # dynamics and never consults these imagined-position Go states.
            position = state.clone()
            invalid = False
            if number <= iterations:
                for parent, child in zip(path, path[1:]):
                    action = next(a for a, c in parent.children.items() if c is child)
                    if position.is_terminal() or action not in position.legal_actions():
                        invalid = True
                        break
                    position.apply_action(action)
            on_iteration(number, root, position, path, {"value": value, "invalid": invalid})

        action, policy = search(
            networks, history, simulations, device, rng, explore=True,
            on_initialization=initialized,
            on_selection=lambda index, *args: on_selection(*args),
            on_iteration=iteration,
        )
        print(f"Move {len(history)}: {state.action_to_string(state.current_player(), action)} "
              f"| {simulations} simulations | root value {final['root'].value():+.3f}", flush=True)
        return action, policy, final["root"].value()

    print(f"Checkpoint: {checkpoint}\nDevice: {device}; komi: {komi:g}", flush=True)
    game = load_go_game(komi)
    state = game.new_initial_state()
    rng = random.Random(seed)
    # Use the same search budget and random stream as the displayed moves.
    # Retain every real position for MuZero's observation history and temperature.
    for move in range(1, start_move):
        if state.is_terminal():
            break
        history.append(state.clone())
        action, _ = search(networks, history, simulations, device, rng, explore=True)
        label = state.action_to_string(state.current_player(), action)
        state.apply_action(action)
        print(f"Move {move}: {label} | advancing to move {start_move}", flush=True)
    if state.is_terminal():
        raise ValueError(f"Game ended after {len(state.history())} moves, "
                         f"before start-move {start_move}; choose an earlier move or another seed")
    render_search(9, iterations, seed, output, moves, simulations,
                  search_runner=run, game=game, neural=True, initial_state=state, rng=rng,
                  description=f"MuZero | {checkpoint.parent.name}/{checkpoint.name} | komi {komi:g}",
                  score_fn=search_score)
    return Path(output).resolve()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="Defaults to the unique checkpoints/**/game_002800.pt")
    parser.add_argument("--moves", type=int, default=1, help="Actual self-play moves to play and show")
    parser.add_argument("--start-move", type=int, default=1,
                        help="First move to visualize (1-based); play earlier moves without rendering")
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--iteration", "--iterations", dest="iterations", type=int, default=4,
                        help="First N iterations to show per move (1..12)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None, help="Defaults to CUDA when available, otherwise CPU")
    parser.add_argument("--komi", type=float, default=None, help="Defaults to checkpoint training komi")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()
    if args.moves < 1 or args.start_move < 1 or args.simulations < 1 or not 1 <= args.iterations <= 12:
        parser.error("moves, start-move and simulations must be positive; iterations must be 1..12")
    try:
        visualize(**vars(args))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
