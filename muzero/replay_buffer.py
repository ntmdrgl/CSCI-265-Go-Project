"""Uniform replay of completed self-play games for 9x9 Go."""

import random
from collections import deque
from dataclasses import dataclass

import torch

from muzero.encoding import encode_observations


@dataclass
class GameHistory:
    """One completed game, with a dense 82-action search policy per move.

    states includes the initial state and the terminal state, so it has one
    more entry than actions and policies. returns is [black_return, white_return],
    obtained from the terminal OpenSpiel state's returns() method.
    """

    states: list
    actions: list
    policies: list
    returns: list


class ReplayBuffer:
    def __init__(self, capacity, batch_size, num_unroll_steps=5):
        self.games = deque(maxlen=capacity)
        self.batch_size = batch_size
        self.num_unroll_steps = num_unroll_steps

    def save_game(self, game):
        """Store a snapshot without retaining GPU tensors or training graphs."""
        if not game.states[-1].is_terminal():
            raise ValueError("Only completed games can be saved")

        self.games.append(GameHistory(
            states=[state.clone() for state in game.states],
            actions=list(game.actions),
            policies=[
                torch.as_tensor(policy, dtype=torch.float32).detach().cpu().clone()
                for policy in game.policies
            ],
            returns=list(game.returns),
        ))

    def sample_game(self):
        """Choose a game uniformly, with replacement across batch samples."""
        return random.choice(self.games)

    def sample_position(self, game):
        """Choose a nonterminal position uniformly within the game."""
        return random.randrange(len(game.actions))

    def make_target(self, game, position):
        """Build root and future targets; terminal/absorbing targets stay zero."""
        num_steps = self.num_unroll_steps + 1
        target_policy = torch.zeros(num_steps, 82)
        target_value = torch.zeros(num_steps)

        for step in range(num_steps):
            index = position + step
            if index >= len(game.actions):
                break
            player = game.states[index].current_player()
            target_policy[step] = game.policies[index]
            target_value[step] = game.returns[player]

        return target_policy, target_value

    def sample_batch(self):
        """Return CPU tensors: observations (B,17,9,9), actions (B,K),
        target_policy (B,K+1,82), and target_value (B,K+1).
        Actions are integer IDs; 81 is pass, including padding after game end.
        """
        batch = {key: [] for key in (
            "observations", "actions", "target_policy", "target_value"
        )}

        for _ in range(self.batch_size):
            game = self.sample_game()
            position = self.sample_position(game)
            actions = game.actions[position:position + self.num_unroll_steps]
            actions += [81] * (self.num_unroll_steps - len(actions))
            target_policy, target_value = self.make_target(game, position)

            batch["observations"].append(encode_observations(game.states, position))
            batch["actions"].append(torch.tensor(actions, dtype=torch.long))
            batch["target_policy"].append(target_policy)
            batch["target_value"].append(target_value)

        return {key: torch.stack(samples) for key, samples in batch.items()}

    def __len__(self):
        return len(self.games)
