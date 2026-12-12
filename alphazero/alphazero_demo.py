import argparse
import math
import random
import time
from collections import deque

import pyspiel
import torch
from torch import nn
import torch.nn.functional as F

BOARD = 9
ACTIONS = BOARD * BOARD + 1
PASS = BOARD * BOARD
COLUMNS = "abcdefghj"


class ResidualBlock(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(),
            nn.Conv2d(num_channels, num_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_channels),
        )

    def forward(self, x):
        return F.relu(self.body(x) + x)


class PredictionNetwork(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_channels, 2, kernel_size=1),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.Linear(2 * BOARD * BOARD, ACTIONS),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(num_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.Linear(BOARD * BOARD, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        return self.policy_head(x), torch.tanh(self.value_head(x))


class AlphaZeroNetwork(nn.Module):
    def __init__(self, num_blocks=2, num_channels=32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(17, num_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])
        self.prediction = PredictionNetwork(num_channels)

    def forward(self, x):
        return self.prediction(self.blocks(self.stem(x)))


def new_game(komi):
    return pyspiel.load_game("go", {"board_size": BOARD, "komi": komi})


def encode(states):
    boards = [torch.tensor(s.observation_tensor(0)).reshape(4, BOARD, BOARD)[:2] for s in states[-8:]]
    padding = torch.zeros(2 * (8 - len(boards)), BOARD, BOARD)
    turn = torch.tensor(states[-1].observation_tensor(0)).reshape(4, BOARD, BOARD)[3:4]
    return torch.cat([padding, *boards, turn])


def move_name(action):
    return "pass" if action == PASS else f"{COLUMNS[action % BOARD]}{action // BOARD + 1}"


def legal_moves(state):
    planes = state.observation_tensor(0)
    mine = planes[:81] if state.current_player() == 0 else planes[81:162]

    def own_eye(point):
        row, col = divmod(point, BOARD)
        return all(mine[(row + dr) * BOARD + col + dc] for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))
                   if 0 <= row + dr < BOARD and 0 <= col + dc < BOARD)

    return [a for a in state.legal_actions() if a != PASS and not own_eye(a)] or [PASS]


class Node:
    def __init__(self, prior=0.0):
        self.prior = prior
        self.state = None
        self.visit_count = 0
        self.value_sum = 0.0
        self.children = {}

    def value(self):
        return self.value_sum / self.visit_count if self.visit_count else 0.0


def select_child(node, rng):
    pb_c = math.log((node.visit_count + 19653) / 19652) + 1.25
    parent_sqrt = math.sqrt(node.visit_count)

    def score(child):
        value = (1 - child.value()) / 2 if child.visit_count else 0.5
        return value + pb_c * parent_sqrt / (child.visit_count + 1) * child.prior

    children = list(node.children.items())
    rng.shuffle(children)
    return max(children, key=lambda item: score(item[1]))


def expand(network, states, node):
    logits, value = network(encode(states).unsqueeze(0))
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
        noise = [rng.gammavariate(0.13, 1) for _ in root.children]
        for child, sample in zip(root.children.values(), noise):
            child.prior = 0.75 * child.prior + 0.25 * sample / sum(noise)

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

    policy = torch.zeros(ACTIONS)
    for action, child in root.children.items():
        policy[action] = child.visit_count / simulations
    if explore and len(states) <= 30:
        action = rng.choices(list(root.children), weights=[c.visit_count for c in root.children.values()])[0]
    else:
        action = max(root.children, key=lambda a: (root.children[a].visit_count, root.children[a].prior))
    return action, policy, root


def self_play(network, game, simulations, rng):
    states, policies = [game.new_initial_state()], []
    while not states[-1].is_terminal():
        action, policy, _ = search(network, states, simulations, rng)
        policies.append(policy)
        state = states[-1].clone()
        state.apply_action(action)
        states.append(state)
    returns = states[-1].returns()
    examples = [(encode(states[:t + 1]), policies[t], returns[states[t].current_player()])
                for t in range(len(policies))]
    return examples, len(policies), returns


def train_step(network, optimizer, batch):
    network.train()
    observations = torch.stack([b[0] for b in batch])
    target_policy = torch.stack([b[1] for b in batch])
    target_value = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    logits, value = network(observations)
    policy_loss = -(target_policy * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    value_loss = (value.squeeze(1) - target_value).square().mean()
    l2 = 1e-4 / 2 * sum(p.square().sum() for p in network.parameters())
    loss = policy_loss + value_loss + l2
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()


def train(network, args, rng):
    game = new_game(args.komi)
    optimizer = torch.optim.SGD(network.parameters(), lr=args.lr, momentum=0.9)
    buffer = deque(maxlen=args.buffer)
    started = time.time()
    for g in range(1, args.games + 1):
        examples, moves, returns = self_play(network, game, args.simulations, rng)
        buffer.extend(examples)
        losses = [train_step(network, optimizer, rng.choices(buffer, k=args.batch_size))
                  for _ in range(args.updates_per_game)]
        winner = "Black" if returns[0] > 0 else "White" if returns[0] < 0 else "draw"
        print(f"Game {g}/{args.games}: {moves} moves, winner {winner}, "
              f"loss {sum(losses) / len(losses):.3f}, {time.time() - started:.0f}s", flush=True)
    torch.save({"network": network.state_dict(),
                "config": {"blocks": args.blocks, "channels": args.channels}}, args.save)
    print(f"Saved {args.save}")


def load(path, blocks, channels):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    blocks, channels = checkpoint["config"]["blocks"], checkpoint["config"]["channels"]
    network = AlphaZeroNetwork(blocks, channels)
    network.load_state_dict(checkpoint["network"])
    print(f"Loaded {path} ({blocks} blocks x {channels} channels)")
    return network


def show_game(network, args, rng):
    states = [new_game(args.komi).new_initial_state()]
    while not states[-1].is_terminal():
        action, _, root = search(network, states, args.simulations, rng, explore=False)
        move = len(states)
        if move <= args.show_moves or move % 20 == 0:
            player = "Black" if states[-1].current_player() == 0 else "White"
            top = sorted(root.children.items(), key=lambda item: (-item[1].visit_count, -item[1].prior))[:3]
            print(f"Move {move}, {player}: value {root.value():+.2f}, "
                  f"legal {len(root.children)}, top: "
                  + ", ".join(f"{move_name(a)} {c.visit_count}/{args.simulations} (prior {c.prior:.2f})"
                              for a, c in top))
            print(f"  plays {move_name(action)}")
        state = states[-1].clone()
        state.apply_action(action)
        states.append(state)
    print(states[-1])
    returns = states[-1].returns()
    print(f"Result after {len(states) - 1} moves: "
          + ("Black wins" if returns[0] > 0 else "White wins" if returns[0] < 0 else "draw"))


def versus_random(network, args, rng):
    wins = losses = draws = 0
    for g in range(args.vs_random):
        state = new_game(args.komi).new_initial_state()
        states, alphazero = [state], g % 2
        while not states[-1].is_terminal():
            if states[-1].current_player() == alphazero:
                action = search(network, states, args.simulations, rng, explore=False)[0]
            else:
                action = rng.choice(states[-1].legal_actions())
            state = states[-1].clone()
            state.apply_action(action)
            states.append(state)
        result = states[-1].returns()[alphazero]
        wins, losses, draws = wins + (result > 0), losses + (result < 0), draws + (result == 0)
    print(f"AlphaZero vs random ({args.vs_random} games): {wins} wins, {losses} losses, {draws} draws")


def main():
    parser = argparse.ArgumentParser(description="AlphaZero on 9x9 Go in one file")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--updates-per-game", type=int, default=4)
    parser.add_argument("--buffer", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--komi", type=float, default=7.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", default="alphazero.pt")
    parser.add_argument("--load")
    parser.add_argument("--show-moves", type=int, default=6)
    parser.add_argument("--vs-random", type=int, default=10)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    if args.load:
        network = load(args.load, args.blocks, args.channels)
    else:
        network = AlphaZeroNetwork(args.blocks, args.channels)
        print(f"Training AlphaZero from scratch: {args.games} self-play games, {args.simulations} simulations per move")
        train(network, args, rng)

    print("\nOne game, AlphaZero against itself:")
    show_game(network, args, rng)
    if args.vs_random:
        print()
        versus_random(network, args, rng)


if __name__ == "__main__":
    main()
