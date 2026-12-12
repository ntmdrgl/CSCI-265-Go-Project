"""Play MuZero against AlphaZero on the same OpenSpiel 9x9 Go board.

python muzero_vs_alphazero.py checkpoints/RUN/game_003000.pt --games 10
Both agents use all legal moves (including pass), equal simulation budgets,
no exploration noise, and alternating colors. AlphaZero searches real states;
MuZero searches learned hidden states, as it does during evaluation.
"""

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from alphazero.alphazero_demo import AlphaZeroNetwork, Node
from evaluate import load_checkpoint, make_openings
from mcts.mcts import select_action
from muzero.encoding import encode_observations
from muzero.game import DEFAULT_KOMI, load_go_game
from train import search as muzero_search, select_child


def load_alphazero(path, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    network = AlphaZeroNetwork(num_blocks=config["blocks"], num_channels=config["channels"])
    network.load_state_dict(checkpoint["network"])
    network = network.to(device).eval().requires_grad_(False)
    metadata = {
        "checkpoint": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "config": config,
        "parameters": sum(p.numel() for p in network.parameters()),
    }
    return network, metadata


@torch.inference_mode()
def alphazero_search(network, states, simulations, device, rng):
    """Use shared PUCT and encoding, but exact Go transitions and leaf results."""
    def expand(node, history):
        observation = encode_observations(history, len(history) - 1).unsqueeze(0).to(device)
        logits, value = network(observation)
        legal = node.state.legal_actions()
        priors = logits[0, legal].softmax(dim=0).cpu().tolist()
        node.children = {a: Node(p) for a, p in zip(legal, priors)}
        return value.item()

    root = Node()
    root.state = states[-1]
    root.value_sum, root.visit_count = expand(root, states), 1
    for _ in range(simulations):
        node, path, history = root, [root], list(states)
        while node.children:
            action, child = select_child(node, rng)
            if child.state is None:
                child.state = node.state.clone()
                child.state.apply_action(action)
            node = child
            path.append(node)
            history.append(node.state)
        if node.state.is_terminal():
            # Terminal states have no current player: use the opponent of the mover.
            value = node.state.returns()[1 - path[-2].state.current_player()]
        else:
            value = expand(node, history)
        for ancestor in reversed(path):
            ancestor.value_sum += value
            ancestor.visit_count += 1
            value = -value
    return select_action(root, 0.0, rng)


def compete(args):
    torch.manual_seed(args.seed)
    muzero, muzero_metadata = load_checkpoint(args.muzero, args.device)
    alphazero, alphazero_metadata = load_alphazero(args.alphazero, args.device)
    game = load_go_game(args.komi)
    # Each pair shares an opening and exchanges colors.
    openings = make_openings(game, (args.games + 1) // 2, args.opening_moves, args.seed)
    output = args.output_dir / datetime.now().strftime("muzero_vs_alphazero_%Y-%m-%d_%H-%M-%S_%f")
    output.mkdir(parents=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(muzero=muzero_metadata, alphazero=alphazero_metadata,
                  rules=str(game), openings=openings,
                  move_selection="All legal moves, no root noise, temperature 0; shared PUCT")
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Shared 9x9 Go, komi={args.komi:g}, simulations={args.simulations}; results: {output}", flush=True)
    print("AlphaZero pass/eye pruning disabled to share the same legal action set.", flush=True)
    if args.games % 2:
        print("Odd game count: MuZero has one extra game as Black.", flush=True)
    results = []
    started = time.perf_counter()
    with (output / "matches.jsonl").open("w", encoding="utf-8") as file:
        for index in range(args.games):
            game_started = time.perf_counter()
            muzero_color = index % 2
            rngs = [random.Random(args.seed + 2 * index + c) for c in range(2)]
            states, actions = [game.new_initial_state()], []
            opening = openings[index // 2]
            for action in opening:
                state = states[-1].clone()
                state.apply_action(action)
                states.append(state)
                actions.append(action)
            while not states[-1].is_terminal():
                color = states[-1].current_player()
                if color == muzero_color:
                    action, _ = muzero_search(muzero, states, args.simulations, args.device,
                                              rngs[color], explore=False)
                else:
                    action = alphazero_search(alphazero, states, args.simulations, args.device, rngs[color])
                state = states[-1].clone()
                state.apply_action(action)
                states.append(state)
                actions.append(action)
            outcome = states[-1].returns()[muzero_color]
            winner = "MuZero" if outcome > 0 else "AlphaZero" if outcome < 0 else "draw"
            result = dict(game=index + 1, seed=args.seed + 2 * index,
                          black="MuZero" if muzero_color == 0 else "AlphaZero",
                          white="AlphaZero" if muzero_color == 0 else "MuZero",
                          winner=winner, muzero_score=(outcome + 1) / 2,
                          returns=states[-1].returns(), moves=len(actions), actions=actions,
                          opening=opening, final_board=str(states[-1]),
                          seconds=time.perf_counter() - game_started)
            results.append(result)
            file.write(json.dumps(result) + "\n")
            file.flush()
            elapsed = time.perf_counter() - started
            eta = timedelta(seconds=round(elapsed / len(results) * (args.games - len(results))))
            print(f"Game {index + 1}/{args.games}: {winner}, moves={len(actions)}, "
                  f"time={result['seconds']:.1f}s, total={elapsed:.1f}s, ETA={eta}", flush=True)
    summary = dict(games=len(results), muzero_wins=sum(r["winner"] == "MuZero" for r in results),
                   alphazero_wins=sum(r["winner"] == "AlphaZero" for r in results),
                   draws=sum(r["winner"] == "draw" for r in results),
                   muzero_score=sum(r["muzero_score"] for r in results) / len(results),
                   seconds=time.perf_counter() - started)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("muzero", type=Path, help="Exact MuZero checkpoint path")
    parser.add_argument("--alphazero", type=Path, default=Path(__file__).parent / "alphazero/alphazero.pt")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    parser.add_argument("--opening-moves", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluations"))
    args = parser.parse_args()
    if args.games < 1 or args.simulations < 1 or args.opening_moves < 0:
        parser.error("games and simulations must be positive; opening-moves must be nonnegative")
    compete(args)


if __name__ == "__main__":
    main()
