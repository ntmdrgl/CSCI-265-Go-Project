"""Uniform replay of completed self-play games for 9x9 Go."""

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path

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

    def save(self, path, games_played):
        """Save compact game data, replacing the previous snapshot when ready."""
        path = Path(path)
        snapshot = {
            "games_played": games_played,
            "games": [
                {
                    "actions": game.actions,
                    "policies": torch.stack(game.policies),
                    "returns": game.returns,
                }
                for game in self.games
            ],
        }
        temporary = path.with_suffix(".tmp")
        torch.save(snapshot, temporary)
        temporary.replace(path)

    def load(self, path, game):
        """Rebuild states using the same game rules, retaining the newest games.

        The current buffer's capacity, batch size, and unroll length are kept.
        Outcomes are recomputed, so changing komi does not retain stale labels.
        Return the training game number associated with the saved snapshot.
        """
        snapshot = torch.load(path, map_location="cpu", weights_only=True)
        self.games.clear()
        for saved in snapshot["games"][-self.games.maxlen:]:
            state = game.new_initial_state()
            states = [state.clone()]
            for action in saved["actions"]:
                state.apply_action(action)
                states.append(state.clone())
            self.games.append(GameHistory(
                states, saved["actions"], list(saved["policies"].unbind()), state.returns()
            ))
        return snapshot["games_played"]

    def sample_position(self, game):
        """Choose a nonterminal position uniformly within the game."""
        return random.randrange(len(game.actions))

    def make_target(self, game, position):
        """Preserve final outcomes through terminal and absorbing Go states.

        Search has no reward head and changes perspective at every ply, so
        padded pass transitions must keep alternating the outcome's sign.
        Terminal policies stay zero because no further real move is played.
        """
        num_steps = self.num_unroll_steps + 1
        target_policy = torch.zeros(num_steps, 82)
        target_value = torch.zeros(num_steps)

        player = game.states[position].current_player()
        for step in range(num_steps):
            index = position + step
            if index < len(game.actions):
                target_policy[step] = game.policies[index]
            target_value[step] = game.returns[player]
            player = 1 - player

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
