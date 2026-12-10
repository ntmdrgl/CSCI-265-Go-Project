"""Regression checks for Go search and reward-free terminal targets."""

import math
import random
import unittest
from types import SimpleNamespace

import torch
import pyspiel

from mcts.mcts import Node, mcts, select_action, select_child
from muzero.replay_buffer import ReplayBuffer
from train import SearchNode, search, select_child as select_neural_child


def pass_biased_networks(pass_wins=False):
    """A 99% pass prior, with consistent values revealing whether pass wins.

    The first action determines the outcome; subsequent values alternate sign.
    This isolates exploration and backup behavior from neural-network training.
    """
    def representation(observation):
        return observation.new_zeros(1, 1, 1, 1)

    def dynamics(hidden, action):
        pass_outcome = 0.99 if pass_wins else -0.99
        is_pass = action.flatten(1).sum(dim=1) == 0
        child_value = torch.where(is_pass, -pass_outcome, pass_outcome).reshape(-1, 1, 1, 1)
        return torch.where(hidden == 0, child_value, -hidden)

    def prediction(hidden):
        logits = hidden.new_full((hidden.shape[0], 82), math.log(0.01 / 81))
        logits[:, 81] = math.log(0.99)
        return logits, hidden.flatten(1)

    return {"representation": representation, "dynamics": dynamics, "prediction": prediction}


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
    def test_neural_selection_explores_beyond_losing_pass(self):
        root = SearchNode(visit_count=65)
        root.children = {a: SearchNode(prior=0.08 / 81) for a in range(81)}
        # Positive child value means passing is losing for the parent.
        root.children[81] = SearchNode(prior=0.92, visit_count=64, value_sum=64 * 0.99)
        action, _ = select_neural_child(root, random.Random(0))
        self.assertNotEqual(action, 81)

    def test_rollout_selection_explores_beyond_losing_pass(self):
        root = Node(0, visit_count=65)
        root.children = {a: Node(0, prior=0.08 / 81) for a in range(81)}
        # Rollout nodes already store value from the move-maker's perspective.
        root.children[81] = Node(0, prior=0.92, visit_count=64, value_sum=64 * -0.99)
        action, _ = select_child(root, random.Random(0))
        self.assertNotEqual(action, 81)

    def test_search_overcomes_pass_prior_when_values_favor_stones(self):
        game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
        for explore in (False, True):
            for seed in (0, 1, 2):
                with self.subTest(explore=explore, seed=seed):
                    action, policy = search(
                        pass_biased_networks(), [game.new_initial_state()], 64,
                        "cpu", random.Random(seed), explore=explore,
                    )
                    self.assertGreater(policy[:81].sum().item(), 0.5)
                    self.assertGreater(policy[:81].count_nonzero().item(), 0)
                    if not explore:
                        self.assertNotEqual(action, 81)
                    self.assertAlmostEqual(policy.sum().item(), 1)

    def test_search_can_still_choose_winning_pass(self):
        game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
        action, policy = search(
            pass_biased_networks(pass_wins=True), [game.new_initial_state()], 64,
            "cpu", random.Random(0), explore=False,
        )
        self.assertEqual(action, 81)
        self.assertGreater(policy[81].item(), 0.5)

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
