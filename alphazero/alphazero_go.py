import argparse
import math
import random
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

from mcts.mcts import add_exploration_noise, select_action
from models.alphazero import AlphaZeroNetwork
from models.muzero import DynamicsNetwork, PredictionNetwork, RepresentationNetwork
from muzero.encoding import encode_observations
from muzero.game import DEFAULT_KOMI, load_go_game
from muzero.loss import muzero_loss
from muzero.replay_buffer import GameHistory, ReplayBuffer
from train import select_child, search as muzero_search


class Node:
    def __init__(self, prior=0.0):
        self.prior = prior
        self.state = None
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}

    def value(self):
        return self.value_sum / self.visit_count if self.visit_count else 0.0


def build_network(blocks, channels, device="cpu"):
    network = AlphaZeroNetwork(num_blocks=blocks, num_channels=channels).to(device)
    network.eval()
    with torch.no_grad():
        network(torch.zeros(1, 17, 9, 9, device=device))
    return network


def legal_moves(state):
    legal = state.legal_actions()
    planes = state.observation_tensor(0)
    mine = planes[:81] if state.current_player() == 0 else planes[81:162]

    def own_eye(point):
        row, col = divmod(point, 9)
        return all(mine[(row + dr) * 9 + col + dc] for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                   if 0 <= row + dr < 9 and 0 <= col + dc < 9)

    return [a for a in legal if a != 81 and not own_eye(a)] or [81]


def expand(network, states, node):
    device = next(network.parameters()).device
    logits, value = network(encode_observations(states, len(states) - 1).unsqueeze(0).to(device))
    actions = legal_moves(node.state)
    mask = torch.full_like(logits[0], -math.inf)
    mask[actions] = 0
    priors = (logits[0] + mask).softmax(dim=-1)
    node.children = {a: Node(priors[a].item()) for a in actions}
    return value.item()


@torch.no_grad()
def search(network, states, simulations, rng, explore=True):
    network.eval()
    root = Node()
    root.state = states[-1]
    root.value_sum, root.visit_count = expand(network, states, root), 1
    if explore:
        add_exploration_noise(root, rng, alpha=0.13)

    for _ in range(simulations):
        node, path, line = root, [root], list(states)
        while node.children:
            action, child = select_child(node, rng)
            if child.state is None:
                child.state = node.state.clone()
                child.state.apply_action(action)
            node = child
            path.append(node)
            line.append(node.state)

        if node.state.is_terminal():
            value = node.state.returns()[1 - path[-2].state.current_player()]
        else:
            value = expand(network, line, node)

        for n in reversed(path):
            n.value_sum += value
            n.visit_count += 1
            value = -value

    policy = torch.zeros(82)
    for action, child in root.children.items():
        policy[action] = child.visit_count / simulations
    temperature = 1.0 if explore and len(states) <= 30 else 0.0
    return select_action(root, temperature, rng), policy


def play_game(network, game, simulations, rng):
    history = GameHistory([game.new_initial_state()], [], [], [])
    while not history.states[-1].is_terminal():
        action, policy = search(network, history.states, simulations, rng)
        state = history.states[-1].clone()
        state.apply_action(action)
        history.actions.append(action)
        history.policies.append(policy)
        history.states.append(state)
    history.returns = history.states[-1].returns()
    return history


def train_step(network, optimizer, batch, device):
    network.train()
    optimizer.zero_grad()
    logits, value = network(batch["observations"].to(device))
    loss = muzero_loss(logits.unsqueeze(1), value.unsqueeze(1), batch["target_policy"].to(device),
                       batch["target_value"].to(device), parameters=network.parameters())
    loss.backward()
    optimizer.step()
    return loss.item()


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    network = build_network(args.blocks, args.channels, args.device)
    optimizer = torch.optim.SGD(network.parameters(), lr=args.lr, momentum=0.9)
    game = load_go_game(args.komi)
    buffer = ReplayBuffer(args.capacity, args.batch_size, num_unroll_steps=0)
    run_dir = Path(args.checkpoints_dir) / datetime.now().strftime("alphazero_%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True)

    for games_played in range(1, args.games + 1):
        history = play_game(network, game, args.simulations, rng)
        buffer.save_game(history)
        losses = [train_step(network, optimizer, buffer.sample_batch(), args.device)
                  for _ in range(args.updates_per_game)]
        print(f"Game {games_played}/{args.games}: moves={len(history.actions)}, "
              f"returns={history.returns}, loss={sum(losses) / len(losses):.4f}", flush=True)
        if games_played % args.checkpoint_every == 0 or games_played == args.games:
            path = run_dir / f"game_{games_played:06d}.pt"
            torch.save({"network": network.state_dict(), "config": vars(args)}, path)
            print(f"Saved checkpoint to {path}", flush=True)
    return run_dir


def load_alphazero(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    network = build_network(checkpoint["config"]["blocks"], checkpoint["config"]["channels"], device)
    network.load_state_dict(checkpoint["network"])
    return network


def load_muzero(path=None, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True) if path else None
    blocks, channels = (checkpoint["config"]["blocks"], checkpoint["config"]["channels"]) if checkpoint else (2, 32)
    networks = nn.ModuleDict({
        "representation": RepresentationNetwork(num_blocks=blocks, num_channels=channels),
        "dynamics": DynamicsNetwork(num_blocks=blocks, num_channels=channels),
        "prediction": PredictionNetwork(),
    }).to(device)
    networks.eval()
    with torch.no_grad():
        networks["prediction"](networks["representation"](torch.zeros(1, 17, 9, 9, device=device)))
    if checkpoint:
        networks.load_state_dict(checkpoint["networks"])
    return networks


def match(alphazero, muzero, games, simulations, komi, device, seed=0):
    results = []
    for g in range(games):
        rng = random.Random(seed + g)
        states = [load_go_game(komi).new_initial_state()]
        alphazero_player = g % 2
        while not states[-1].is_terminal():
            if states[-1].current_player() == alphazero_player:
                action, _ = search(alphazero, states, simulations, rng, explore=False)
            else:
                action, _ = muzero_search(muzero, states, simulations, device, rng, explore=False)
            state = states[-1].clone()
            state.apply_action(action)
            states.append(state)
        result = states[-1].returns()[alphazero_player]
        results.append(result)
        print(f"Game {g + 1}/{games}: AlphaZero as {'Black' if alphazero_player == 0 else 'White'}, "
              f"moves={len(states) - 1}, {'win' if result > 0 else 'loss' if result < 0 else 'draw'}", flush=True)
    wins, losses = sum(r > 0 for r in results), sum(r < 0 for r in results)
    print(f"AlphaZero vs MuZero: {wins} wins, {losses} losses, {games - wins - losses} draws", flush=True)
    return wins, losses, games - wins - losses


def main():
    parser = argparse.ArgumentParser(description="AlphaZero for 9x9 Go")
    commands = parser.add_subparsers(dest="command", required=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    t = commands.add_parser("train")
    t.add_argument("--games", type=int, default=500)
    t.add_argument("--simulations", type=int, default=32)
    t.add_argument("--blocks", type=int, default=2)
    t.add_argument("--channels", type=int, default=32)
    t.add_argument("--capacity", type=int, default=250)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--updates-per-game", type=int, default=4)
    t.add_argument("--lr", type=float, default=0.01)
    t.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    t.add_argument("--device", default=device)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--checkpoints-dir", default="checkpoints")
    t.add_argument("--checkpoint-every", type=int, default=100)

    m = commands.add_parser("match")
    m.add_argument("--alphazero", required=True)
    m.add_argument("--muzero")
    m.add_argument("--games", type=int, default=20)
    m.add_argument("--simulations", type=int, default=256)
    m.add_argument("--komi", type=float, default=DEFAULT_KOMI)
    m.add_argument("--device", default=device)
    m.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()
    if args.command == "train":
        train(args)
    else:
        match(load_alphazero(args.alphazero, args.device), load_muzero(args.muzero, args.device),
              args.games, args.simulations, args.komi, args.device, args.seed)


if __name__ == "__main__":
    main()
