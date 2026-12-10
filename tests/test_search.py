"""Regression checks for Go search and reward-free terminal targets."""

import random
import unittest
from types import SimpleNamespace

import torch

from mcts.mcts import Node, mcts, select_action, select_child
from muzero.replay_buffer import ReplayBuffer
from train import search


class OneMoveGame:
    """Action 0 wins for the root player; action 1 loses."""

    def __init__(self, action=None):
        self.action = action

    def clone(self):
        return OneMoveGame(self.action)

    def is_terminal(self):
        return self.action is not None

    def legal_actions(self):
        return [] if self.is_terminal() else [0, 1]

    def current_player(self):
        return -4 if self.is_terminal() else 0

    def history(self):
        return [] if self.action is None else [self.action]

    def apply_action(self, action):
        assert not self.is_terminal()
        self.action = action

    def returns(self):
        return [1, -1] if self.action == 0 else [-1, 1]


class SearchTests(unittest.TestCase):
    def test_zero_temperature_samples_only_maximum_visit_ties(self):
        root = Node(0)
        root.children = {0: Node(0, visit_count=5),
                         1: Node(0, visit_count=5),
                         2: Node(0, visit_count=1)}
        choices = {select_action(root, 0, random.Random(seed))
                   for seed in range(30)}
        self.assertEqual(choices, {0, 1})

    def test_puct_ties_use_seeded_rng(self):
        root = Node(0, visit_count=1)
        root.children = {a: Node(0, prior=0.5) for a in (0, 1)}
        choices = {select_child(root, random.Random(seed))[0]
                   for seed in range(30)}
        self.assertEqual(choices, {0, 1})
        self.assertEqual(select_child(root, random.Random(7))[0],
                         select_child(root, random.Random(7))[0])

    def test_exact_mcts_prefers_terminal_win_and_preserves_callbacks(self):
        iterations, selections = [], []
        action, policy, value = mcts(
            OneMoveGame(), simulations=32, rng=random.Random(0),
            root_noise=False, temperature=0,
            on_iteration=lambda *args: iterations.append(args),
            on_selection=lambda *args: selections.append(args),
        )
        self.assertEqual(action, 0)
        self.assertGreater(policy[0], policy[1])
        self.assertAlmostEqual(sum(policy.values()), 1)
        self.assertGreater(value, 0)
        self.assertEqual(len(iterations), 32)
        self.assertEqual(len(selections), 32)

    def test_action_selection_rejects_unvisited_tree(self):
        root = Node(0, children={0: Node(0)})
        for temperature in (0, 1):
            with self.assertRaises(ValueError):
                select_action(root, temperature, random.Random(0))

    def test_neural_search_rejects_invalid_inputs_before_inference(self):
        for states, simulations in (([], 1), ([OneMoveGame(0)], 1),
                                    ([OneMoveGame()], 0)):
            with self.assertRaises(ValueError):
                search(None, states, simulations, 'cpu', random.Random(0))

    def test_terminal_outcome_survives_unroll_for_either_player(self):
        buffer = ReplayBuffer(1, 1, num_unroll_steps=4)
        for player in (0, 1):
            for outcome in (-1, 0, 1):
                returns = [outcome, -outcome]
                game = SimpleNamespace(
                    states=[SimpleNamespace(current_player=lambda: player),
                            OneMoveGame(0)],
                    actions=[81], policies=[torch.ones(82) / 82],
                    returns=returns,
                )
                policy, value = buffer.make_target(game, 0)
                expected = torch.tensor([returns[(player + k) % 2]
                                         for k in range(5)], dtype=torch.float32)
                self.assertTrue(torch.equal(value, expected))
                self.assertTrue(torch.equal(policy[0], game.policies[0]))
                self.assertEqual(torch.count_nonzero(policy[1:]).item(), 0)
                # A winning final action must still back up as a win.
                self.assertEqual(-value[1].item(), returns[player])


if __name__ == '__main__':
    unittest.main()
