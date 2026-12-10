"""Single-process MuZero training for 9x9 Go.

Example: python train.py --games 1000
Resume:  python train.py --games 2000 --resume checkpoints/RUN/game_001000.pt
"""

import argparse
import json
import math
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pyspiel
import torch

from mcts.mcts import add_exploration_noise, select_action
from models.muzero import DynamicsNetwork, PredictionNetwork, RepresentationNetwork
from muzero.encoding import encode_action, encode_observations
from muzero.loss import muzero_loss, scale_gradient
from muzero.replay_buffer import GameHistory, ReplayBuffer


@dataclass
class SearchNode:
    """Values are from the perspective of the player to move at this node."""

    prior: float = 0.0
    hidden_state: torch.Tensor | None = None
    visit_count: int = 0
    value_sum: float = 0.0
    children: dict = field(default_factory=dict)

    def value(self):
        return self.value_sum / self.visit_count if self.visit_count else 0.0


def expand_node(node, hidden_state, logits, actions):
    node.hidden_state = hidden_state
    priors = torch.softmax(logits[0, actions], dim=-1).cpu().tolist()
    node.children = {
        action: SearchNode(prior=prior) for action, prior in zip(actions, priors)
    }


def select_child(node, rng):
    def score(child):
        exploration = math.log((node.visit_count + 19653) / 19652) + 1.25
        exploration *= math.sqrt(node.visit_count) / (child.visit_count + 1)
        # The child's value belongs to the opponent; normalize to [0, 1].
        value = (1 - child.value()) / 2 if child.visit_count else 0.0
        return value + exploration * child.prior

    # Randomize ties rather than consistently favoring one board coordinate.
    children = list(node.children.items())
    rng.shuffle(children)
    return max(children, key=lambda item: score(item[1]))


@torch.no_grad()
def search(networks, states, simulations, device, rng, explore=True):
    """Mask real legal moves at the root; imagine deeper states using dynamics."""
    if not states:
        raise ValueError("states must contain a nonterminal root state")
    if states[-1].is_terminal():
        raise ValueError("Cannot search a terminal state")
    if simulations < 1:
        raise ValueError("simulations must be positive")
    observation = encode_observations(states, len(states) - 1).unsqueeze(0).to(device)
    hidden = networks["representation"](observation)
    logits, value = networks["prediction"](hidden)
    root = SearchNode(visit_count=1, value_sum=value.item())
    expand_node(root, hidden, logits, states[-1].legal_actions())
    if explore:
        add_exploration_noise(root, rng, alpha=0.13)

    for _ in range(simulations):
        node = root
        path = [node]
        while node.children:
            action, child = select_child(node, rng)
            parent = node
            node = child
            path.append(node)

        plane = encode_action(action).unsqueeze(0).to(device)
        hidden = networks["dynamics"](parent.hidden_state, plane)
        logits, value = networks["prediction"](hidden)
        expand_node(node, hidden, logits, list(range(82)))

        # Alternate perspective at each ply. With no reward head, replay must
        # preserve the outcome in terminal/absorbing value targets as well.
        value = value.item()
        for node in reversed(path):
            node.value_sum += value
            node.visit_count += 1
            value = -value

    policy = torch.zeros(82)
    for action, child in root.children.items():
        policy[action] = child.visit_count / simulations
    temperature = 1.0 if explore and len(states) - 1 < 30 else 0.0
    action = select_action(root, temperature, rng)
    return action, policy


@torch.no_grad()
def play_game(networks, game, simulations, device, rng):
    """Collect a complete self-play game using the current networks."""
    networks.eval()
    state = game.new_initial_state()
    states, actions, policies = [state.clone()], [], []

    while not state.is_terminal():
        action, policy = search(networks, states, simulations, device, rng)
        actions.append(action)
        policies.append(policy)
        state.apply_action(action)
        states.append(state.clone())

    return GameHistory(states, actions, policies, state.returns())


def train_step(networks, optimizer, batch, device):
    networks.train()
    optimizer.zero_grad()
    hidden = networks["representation"](batch["observations"].to(device))
    policy, value = networks["prediction"](hidden)
    policies, values = [policy], [value]

    for actions in batch["actions"].unbind(dim=1):
        planes = torch.stack([encode_action(action.item()) for action in actions]).to(device)
        hidden = networks["dynamics"](hidden, planes)
        policy, value = networks["prediction"](hidden)
        policies.append(policy)
        values.append(value)
        hidden = scale_gradient(hidden, 0.5)

    loss = muzero_loss(
        torch.stack(policies, dim=1),
        torch.stack(values, dim=1),
        batch["target_policy"].to(device),
        batch["target_value"].to(device),
        parameters=networks.parameters(),
    )
    loss.backward()
    optimizer.step()
    return loss.item()


def save_checkpoint(run_dir, networks, optimizer, games_played, training_steps, args, training_loss=None, *, replay_buffer=None):
    """Archive model weights and replace this run's latest compact replay."""
    if replay_buffer is not None:
        replay_buffer.save(run_dir / "replay_latest.pt", games_played)
    path = run_dir / f"game_{games_played:06d}.pt"
    torch.save({
        "networks": networks.state_dict(),
        "optimizer": optimizer.state_dict(),
        "games_played": games_played,
        "training_steps": training_steps,
        "training_loss": training_loss,
        "config": vars(args),
    }, path)
    return path


def train(args):
    run_started = time.perf_counter()
    started_at = datetime.now().astimezone()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device(args.device)
    checkpoint = torch.load(args.resume, map_location=device, weights_only=True) if args.resume else None
    if checkpoint:
        args.blocks = checkpoint["config"]["blocks"]
        args.channels = checkpoint["config"]["channels"]

    networks = torch.nn.ModuleDict({
        "representation": RepresentationNetwork(num_blocks=args.blocks, num_channels=args.channels),
        "dynamics": DynamicsNetwork(num_blocks=args.blocks, num_channels=args.channels),
        "prediction": PredictionNetwork(),
    }).to(device)

    # Materialize lazy prediction layers before creating the optimizer.
    networks.eval()
    with torch.no_grad():
        hidden = networks["representation"](torch.zeros(1, 17, 9, 9, device=device))
        networks["prediction"](hidden)

    optimizer = torch.optim.SGD(networks.parameters(), lr=args.lr, momentum=0.9, weight_decay=0)
    games_played = training_steps = 0
    training_loss = None
    if checkpoint:
        networks.load_state_dict(checkpoint["networks"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        games_played = checkpoint["games_played"]
        training_steps = checkpoint["training_steps"]
        training_loss = checkpoint.get("training_loss")
        args.lr = optimizer.param_groups[0]["lr"]

    game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
    buffer = ReplayBuffer(args.capacity, args.batch_size, args.unroll_steps)
    replay_game = None
    if checkpoint:
        replay_path = Path(args.resume).parent / "replay_latest.pt"
        if replay_path.exists():
            replay_game = buffer.load(replay_path, game)
        else:
            print("No replay snapshot found; starting with an empty buffer.", flush=True)
    warmup_games = 0 if len(buffer) else args.warmup_games

    # Include the time so separate runs on the same date have separate folders.
    run_dir = Path(args.checkpoints_dir) / started_at.strftime("muzero_%Y-%m-%d_%H-%M-%S_%f")
    run_dir.mkdir(parents=True)
    config = {
        "started_at": started_at.isoformat(),
        "parameters": vars(args),
        "starting_game": games_played,
        "starting_training_step": training_steps,
        "starting_replay_games": len(buffer),
        "replay_snapshot_game": replay_game,
        "warmup_games_this_run": warmup_games,
        "game": {"name": "go", "board_size": 9, "komi": 7.5},
        "optimizer": {
            "name": "SGD",
            "learning_rate": optimizer.param_groups[0]["lr"],
            "momentum": optimizer.param_groups[0]["momentum"],
            "weight_decay": 0,
        },
        "loss": {"l2_weight_decay": 1e-4, "hidden_state_gradient_scale": 0.5},
        "search": {
            "pb_c_base": 19652,
            "pb_c_init": 1.25,
            "dirichlet_alpha": 0.15,
            "noise_fraction": 0.25,
            "sampling_moves": 30,
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    print(f"Device: {device}; starting at game {games_played}, update {training_steps}", flush=True)
    print(f"Run folder: {run_dir}", flush=True)
    if replay_game is not None:
        print(f"Restored {len(buffer)} replay games from the latest snapshot (game {replay_game}).", flush=True)

    # Restored experience is already available for training, so skip warm-up.
    warmup_seconds = 0.0
    remaining_training_games = max(0, args.games - games_played)
    for i in range(warmup_games):
        started = time.perf_counter()
        history = play_game(networks, game, args.simulations, device, rng)
        buffer.save_game(history)
        elapsed = time.perf_counter() - started
        warmup_seconds += elapsed
        # Until updates begin, estimate the remaining run using generation time.
        average_time = warmup_seconds / (i + 1)
        remaining_games = warmup_games - i - 1 + remaining_training_games
        eta = timedelta(seconds=round(average_time * remaining_games))
        total_time = timedelta(seconds=int(time.perf_counter() - run_started))
        print(
            f"Warm-up {i + 1}/{warmup_games}: {len(history.actions)} moves, "
            f"time={elapsed:.1f}s, total_time={total_time}, eta={eta}",
            flush=True,
        )

    training_seconds = 0.0
    for completed_games, games_played in enumerate(range(games_played + 1, args.games + 1), start=1):
        started = time.perf_counter()
        history = play_game(networks, game, args.simulations, device, rng)
        buffer.save_game(history)
        losses = []
        for _ in range(args.updates_per_game):
            losses.append(train_step(networks, optimizer, buffer.sample_batch(), device))
            training_steps += 1

        training_loss = sum(losses) / len(losses)
        elapsed = time.perf_counter() - started
        training_seconds += elapsed
        average_time = training_seconds / completed_games
        eta = timedelta(seconds=round(average_time * (args.games - games_played)))
        total_time = timedelta(seconds=int(time.perf_counter() - run_started))
        print(
            f"Game {games_played}/{args.games}: moves={len(history.actions)}, "
            f"returns={history.returns}, loss={training_loss:.4f}, "
            f"updates={training_steps}, buffer={len(buffer)}, "
            f"time={elapsed:.1f}s, total_time={total_time}, eta={eta}",
            flush=True,
        )
        if args.checkpoint_every and games_played % args.checkpoint_every == 0:
            path = save_checkpoint(
                run_dir, networks, optimizer, games_played, training_steps, args,
                training_loss, replay_buffer=buffer,
            )
            print(f"Saved checkpoint to {path}", flush=True)

    path = save_checkpoint(
        run_dir, networks, optimizer, games_played, training_steps, args,
        training_loss, replay_buffer=buffer,
    )
    print(f"Saved checkpoint to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=1000, help="Total training games, excluding warm-up")
    parser.add_argument("--warmup-games", type=int, default=25)
    parser.add_argument("--capacity", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--updates-per-game", type=int, default=1)
    parser.add_argument("--unroll-steps", type=int, default=5)
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints-dir", default="checkpoints", help="Parent directory for dated run folders")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Save every N training games; 0 saves only at the end")
    parser.add_argument("--resume", help="Restore a checkpoint and the latest replay snapshot from its run folder")

    args = parser.parse_args()
    for name in ("capacity", "batch_size", "updates_per_game", "simulations", "channels"):
        if getattr(args, name) < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")
    for name in ("games", "warmup_games", "unroll_steps", "blocks", "checkpoint_every"):
        if getattr(args, name) < 0:
            parser.error(f"{name.replace('_', '-')} must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
