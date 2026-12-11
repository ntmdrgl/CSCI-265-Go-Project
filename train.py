"""MuZero training for 9x9 Go with batched self-play inference.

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
from functools import lru_cache
from pathlib import Path

import torch

from mcts.mcts import add_exploration_noise, select_action
from models.muzero import DynamicsNetwork, PredictionNetwork, RepresentationNetwork
from muzero.diagnostics import write_diagnostics
from muzero.encoding import encode_action, encode_observations
from muzero.game import DEFAULT_KOMI, load_go_game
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


def expand_nodes(nodes, hidden, logits, values, legal_actions=None):
    """Expand a batch, transferring policies and values to the CPU together."""
    if legal_actions is not None:
        mask = torch.zeros(logits.shape, dtype=torch.bool)
        for i, actions in enumerate(legal_actions):
            mask[i, actions] = True
        logits = logits.masked_fill(~mask.to(logits.device), -torch.inf)
    predictions = torch.cat((logits.softmax(dim=-1), values.reshape(-1, 1)), dim=1).cpu().tolist()
    for i, (node, prediction) in enumerate(zip(nodes, predictions)):
        node.hidden_state = hidden[i:i + 1]
        actions = range(82) if legal_actions is None else legal_actions[i]
        node.children = {action: SearchNode(prior=prediction[action]) for action in actions}
    return [prediction[-1] for prediction in predictions]


def select_child(node, rng):
    # Randomize ties rather than consistently favoring one board coordinate.
    children = list(node.children.items())
    rng.shuffle(children)
    return max(children, key=lambda item: search_score(node, item[1]))


def search_score(parent, child):
    """PUCT from the parent's perspective, also used by search visualization."""
    pb_c = math.log((parent.visit_count + 19653) / 19652) + 1.25
    value = (1 - child.value()) / 2 if child.visit_count else 0.5
    exploration = pb_c * (math.sqrt(parent.visit_count) / (child.visit_count + 1))
    return value + exploration * child.prior


@lru_cache(maxsize=None)
def cached_action_planes(device):
    """Keep the 82 read-only action planes on each inference device."""
    return torch.stack([encode_action(action) for action in range(82)]).to(device)


@torch.inference_mode()
def batched_search(networks, histories, simulations, device, rngs, explore=True, *,
                   on_initialization=None, on_selection=None, on_iteration=None):
    """Run independent trees, evaluating one leaf per tree in each GPU batch.

    Optional synchronous observers receive the batch index first, followed by
    (root, value, pre-noise priors), (parent, action, child), or
    (iteration, root, path, leaf value). Iterations are reported after backup.
    Observers must not mutate the tree or consume its random stream.
    """
    if not histories or any(not states for states in histories):
        raise ValueError("states must contain a nonterminal root state")
    if any(states[-1].is_terminal() for states in histories):
        raise ValueError("Cannot search a terminal state")
    if simulations < 1:
        raise ValueError("simulations must be positive")
    observations = torch.stack([
        encode_observations(states, len(states) - 1) for states in histories
    ]).to(device)
    hidden = networks["representation"](observations)
    action_planes = cached_action_planes(hidden.device)
    logits, value = networks["prediction"](hidden)
    roots = [SearchNode(visit_count=1) for _ in histories]
    values = expand_nodes(roots, hidden, logits, value,
                          [states[-1].legal_actions() for states in histories])
    for root, value in zip(roots, values):
        root.value_sum = value
    priors = [{a: c.prior for a, c in root.children.items()} for root in roots] if on_initialization else None
    if explore:
        for root, rng in zip(roots, rngs):
            add_exploration_noise(root, rng, alpha=0.13)
    if on_initialization:
        for i, (root, value) in enumerate(zip(roots, values)):
            on_initialization(i, root, value, priors[i])

    for iteration in range(1, simulations + 1):
        paths, parents, leaves, actions = [], [], [], []
        for i, (root, rng) in enumerate(zip(roots, rngs)):
            node = root
            path = [node]
            while node.children:
                action, child = select_child(node, rng)
                if on_selection:
                    on_selection(i, node, action, child)
                parent = node
                node = child
                path.append(node)
            paths.append(path)
            parents.append(parent.hidden_state)
            leaves.append(node)
            actions.append(action)

        planes = action_planes[torch.tensor(actions, device=hidden.device)]
        hidden = networks["dynamics"](torch.cat(parents), planes)
        logits, value = networks["prediction"](hidden)
        values = expand_nodes(leaves, hidden, logits, value)

        # Alternate perspective at each ply. With no reward head, replay must
        # preserve the outcome in terminal/absorbing value targets as well.
        for path, value in zip(paths, values):
            for node in reversed(path):
                node.value_sum += value
                node.visit_count += 1
                value = -value
        if on_iteration:
            for i, (root, path, value) in enumerate(zip(roots, paths, values)):
                on_iteration(i, iteration, root, path, value)

    results = []
    for root, states, rng in zip(roots, histories, rngs):
        policy = torch.zeros(82)
        for action, child in root.children.items():
            policy[action] = child.visit_count / simulations
        temperature = 1.0 if explore and len(states) - 1 < 30 else 0.0
        results.append((select_action(root, temperature, rng), policy))
    return results


def search(networks, states, simulations, device, rng, explore=True, **observers):
    """Single-game entry point used by evaluation."""
    return batched_search(networks, [states], simulations, device, [rng], explore, **observers)[0]


@torch.inference_mode()
def play_games(networks, game, simulations, device, rng, num_games):
    """Play a group with frozen weights, batching inference across active games."""
    networks.eval()
    histories = [GameHistory([game.new_initial_state()], [], [], []) for _ in range(num_games)]
    rngs = [random.Random(rng.getrandbits(64)) for _ in histories]
    active = list(range(num_games))
    while active:
        results = batched_search(
            networks, [histories[i].states for i in active], simulations,
            device, [rngs[i] for i in active],
        )
        for i, (action, policy) in zip(active, results):
            history = histories[i]
            state = history.states[-1].clone()
            state.apply_action(action)
            history.actions.append(action)
            history.policies.append(policy)
            history.states.append(state)
        active = [i for i in active if not histories[i].states[-1].is_terminal()]
    for history in histories:
        history.returns = history.states[-1].returns()
    return histories


def play_game(networks, game, simulations, device, rng):
    """Collect one game using the same batched inference path."""
    return play_games(networks, game, simulations, device, rng, 1)[0]


def train_step(networks, optimizer, batch, device):
    networks.train()
    optimizer.zero_grad()
    hidden = networks["representation"](batch["observations"].to(device))
    policy, value = networks["prediction"](hidden)
    policies, values = [policy], [value]

    action_planes = cached_action_planes(hidden.device)
    for actions in batch["actions"].to(device).unbind(dim=1):
        hidden = networks["dynamics"](hidden, action_planes[actions])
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
    new_checkpoint = not path.exists()
    torch.save({
        "networks": networks.state_dict(),
        "optimizer": optimizer.state_dict(),
        "games_played": games_played,
        "training_steps": training_steps,
        "training_loss": training_loss,
        "config": vars(args),
    }, path)
    if replay_buffer is not None and new_checkpoint:
        write_diagnostics(run_dir, networks, replay_buffer, next(networks.parameters()).device,
                          games_played, training_steps,
                          samples=getattr(args, "diagnostic_samples", 32), seed=args.seed)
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

    game = load_go_game(args.komi)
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
        "game": {"name": "go", "board_size": 9, "komi": args.komi},
        "optimizer": {
            "name": "SGD",
            "learning_rate": optimizer.param_groups[0]["lr"],
            "momentum": optimizer.param_groups[0]["momentum"],
            "weight_decay": 0,
        },
        "loss": {"l2_weight_decay": 1e-4, "hidden_state_gradient_scale": 0.5},
        "training": {"updates_per_iteration": args.updates_per_iteration, "self_play_games": args.self_play_games},
        "search": {
            "pb_c_base": 19652,
            "pb_c_init": 1.25,
            "dirichlet_alpha": 0.13,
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
    for first_game in range(0, warmup_games, args.self_play_games):
        started = time.perf_counter()
        count = min(args.self_play_games, warmup_games - first_game)
        histories = play_games(networks, game, args.simulations, device, rng, count)
        for history in histories:
            buffer.save_game(history)
        elapsed = time.perf_counter() - started
        warmup_seconds += elapsed
        # Until updates begin, estimate the remaining run using generation time.
        completed = first_game + count
        average_time = warmup_seconds / completed
        remaining_games = warmup_games - completed + remaining_training_games
        eta = timedelta(seconds=round(average_time * remaining_games))
        total_time = timedelta(seconds=int(time.perf_counter() - run_started))
        print(
            f"Warm-up games {first_game + 1}-{completed}/{warmup_games}: "
            f"moves={[len(history.actions) for history in histories]}, "
            f"time={elapsed:.1f}s, total_time={total_time}, eta={eta}",
            flush=True,
        )

    write_diagnostics(run_dir, networks, buffer, device, games_played, training_steps,
                      samples=args.diagnostic_samples, seed=args.seed)
    training_seconds = 0.0
    starting_game = games_played
    while games_played < args.games:
        started = time.perf_counter()
        previous_game = games_played
        count = min(args.self_play_games, args.games - games_played)
        histories = play_games(networks, game, args.simulations, device, rng, count)
        for history in histories:
            buffer.save_game(history)
        games_played += count

        # Sample a fresh replay batch for each optimizer step.
        losses = []
        for _ in range(args.updates_per_iteration):
            losses.append(train_step(networks, optimizer, buffer.sample_batch(), device))
            training_steps += 1
        training_loss = sum(losses) / len(losses)

        elapsed = time.perf_counter() - started
        training_seconds += elapsed
        average_time = training_seconds / (games_played - starting_game)
        eta = timedelta(seconds=round(average_time * (args.games - games_played)))
        total_time = timedelta(seconds=int(time.perf_counter() - run_started))
        print(
            f"Games {previous_game + 1}-{games_played}/{args.games}: "
            f"moves={[len(history.actions) for history in histories]}, "
            f"returns={[history.returns for history in histories]}, loss={training_loss:.4f}, "
            f"updates={training_steps}, buffer={len(buffer)}, "
            f"time={elapsed:.1f}s, total_time={total_time}, eta={eta}",
            flush=True,
        )
        if args.checkpoint_every and games_played // args.checkpoint_every > previous_game // args.checkpoint_every:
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
    parser.add_argument("--warmup-games", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128, help="Replay segments per training update")
    parser.add_argument("--updates-per-iteration", type=int, default=4,
                        help="Fresh replay batches to train after each self-play group")
    parser.add_argument("--self-play-games", type=int, default=8,
                        help="Concurrent self-play games per training iteration")
    parser.add_argument("--unroll-steps", type=int, default=5)
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoints-dir", default="checkpoints", help="Parent directory for dated run folders")
    parser.add_argument("--checkpoint-every", type=int, default=50,
                        help="Save after a group crosses each N-game interval; 0 saves only at the end")
    parser.add_argument("--resume", help="Restore a checkpoint and the latest replay snapshot from its run folder")
    parser.add_argument("--diagnostic-samples", type=int, default=32,
                        help="Replay roots per diagnostic report, plus six fixed probes; 0 disables")

    args = parser.parse_args()
    for name in ("capacity", "batch_size", "updates_per_iteration", "self_play_games", "simulations", "channels"):
        if getattr(args, name) < 1:
            parser.error(f"{name.replace('_', '-')} must be positive")
    for name in ("games", "warmup_games", "unroll_steps", "blocks", "checkpoint_every", "diagnostic_samples"):
        if getattr(args, name) < 0:
            parser.error(f"{name.replace('_', '-')} must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
