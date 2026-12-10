"""Diagnostics must detect controlled errors without changing training state."""

import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch

from muzero.diagnostics import prediction_diagnostics, replay_summary, write_diagnostics
from muzero.game import load_go_game
from muzero.replay_buffer import GameHistory, ReplayBuffer
from test_muzero import small_networks


def make_game(actions):
    state = load_go_game().new_initial_state()
    states, policies = [state.clone()], []
    for action in actions:
        policies.append(torch.nn.functional.one_hot(torch.tensor(action), 82).float())
        state.apply_action(action)
        states.append(state.clone())
    return GameHistory(states, actions, policies, state.returns())


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)
        self.buffer = ReplayBuffer(4, 2, 5)
        self.buffer.save_game(make_game([81, 81]))
        self.buffer.save_game(make_game([0, 80, 1, 79, 81, 81]))

    def test_replay_weights_and_padding_are_exact(self):
        result = replay_summary(self.buffer)
        self.assertEqual(result["games"], 2)
        self.assertEqual(result["positions"], 8)
        self.assertEqual(result["expected_short_game_sample_fraction"], 0.5)
        self.assertEqual(result["short_game_position_fraction"], 0.25)
        self.assertEqual(result["short_game_sampling_multiplier"], 2)
        # Each position in the 2-move game has 3x the probability of one in the 6-move game.
        self.assertEqual(result["lengths"][0]["per_position_sampling_multiplier"] /
                         result["lengths"][1]["per_position_sampling_multiplier"], 3)
        self.assertAlmostEqual(result["expected_sampled_pass_action_fraction"], 2 / 3)
        self.assertEqual(result["stored_pass_action_fraction"], 0.5)
        self.assertAlmostEqual(result["expected_padding_fraction"], (0.7 + 1 / 3) / 2)
        self.buffer.num_unroll_steps = 0
        self.assertEqual(replay_summary(self.buffer)["expected_padding_fraction"], 0)

    def test_reports_do_not_change_network_rng_or_replay(self):
        torch.manual_seed(7)
        networks = small_networks().train()
        networks["prediction"].eval()  # Preserve mixed module modes too.
        before = {name: value.clone() for name, value in networks.state_dict().items()}
        modes = [module.training for module in networks.modules()]
        tracking = [module.track_running_stats for module in networks.modules()
                    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)]
        for parameter in networks.parameters():
            parameter.grad = torch.ones_like(parameter)
        python_rng, torch_rng = random.getstate(), torch.get_rng_state()
        replay_before = [history.states[-1].serialize() for history in self.buffer.games]
        bn, dynamics = prediction_diagnostics(networks, self.buffer, "cpu", samples=8)
        self.assertEqual(bn["roots"], 14)
        self.assertGreater(bn["mean_policy_tv"], 0)
        self.assertEqual(len(bn["fixed_probes"]), 6)
        self.assertGreater(dynamics["stone"]["nonterminal_branches"], 0)
        self.assertGreater(dynamics["pass"]["terminal_branches"], 0)
        self.assertEqual(modes, [module.training for module in networks.modules()])
        self.assertEqual(tracking, [module.track_running_stats for module in networks.modules()
                                   if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)])
        self.assertTrue(all(torch.equal(value, before[name]) for name, value in networks.state_dict().items()))
        self.assertTrue(all(torch.equal(parameter.grad, torch.ones_like(parameter)) for parameter in networks.parameters()))
        self.assertEqual(random.getstate(), python_rng)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))
        self.assertEqual(replay_before, [history.states[-1].serialize() for history in self.buffer.games])
        again = prediction_diagnostics(networks, self.buffer, "cpu", samples=8)
        self.assertEqual((bn, dynamics), again)

    def test_terminal_reference_and_controlled_model_disagreement(self):
        networks = small_networks()
        # Real observations always predict +0.25, imagined children -0.75.
        def prediction(hidden):
            value = hidden[:, :1].mean(dim=(2, 3))
            logits = hidden.new_zeros(hidden.shape[0], 82)
            logits[:, 81] = value[:, 0] * 4
            return logits, value

        with patch.object(networks["representation"], "forward",
                          side_effect=lambda observations: observations.new_full((len(observations), 4, 9, 9), 0.25)), \
                patch.object(networks["dynamics"], "forward",
                             side_effect=lambda hidden, actions: hidden.new_full(hidden.shape, -0.75)), \
                patch.object(networks["prediction"], "forward", side_effect=prediction):
            bn, dynamics = prediction_diagnostics(networks, self.buffer, "cpu", samples=2)
        self.assertEqual(bn["mean_abs_value_gap"], 0)
        self.assertEqual(dynamics["stone"]["mean_abs_value_gap"], 1)
        self.assertGreater(dynamics["stone"]["mean_policy_tv"], 0)
        terminal = next(branch for branch in dynamics["branches"]
                        if branch["probe"] == "after_opening_pass_white" and branch["kind"] == "pass")
        self.assertTrue(terminal["terminal"])
        self.assertEqual(terminal["next_player"], 0)
        self.assertEqual(terminal["reference_value"], -1)
        self.assertEqual(terminal["abs_value_gap"], 0.25)
        self.assertNotIn("policy_tv", terminal)

    def test_modes_restore_on_error_and_reports_append(self):
        networks = small_networks().train()
        modes = [module.training for module in networks.modules()]
        with patch.object(networks["dynamics"], "forward", side_effect=RuntimeError("probe error")):
            with self.assertRaisesRegex(RuntimeError, "probe error"):
                prediction_diagnostics(networks, self.buffer, "cpu", samples=2)
        self.assertEqual(modes, [module.training for module in networks.modules()])
        self.assertTrue(all(module.track_running_stats for module in networks.modules()
                            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)))
        with tempfile.TemporaryDirectory(dir=".venv", prefix="diagnostics-test-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            write_diagnostics(root, networks, self.buffer, "cpu", 0, 0, samples=0)
            self.assertFalse((root / "diagnostics.jsonl").exists())
            for games, steps in ((8, 1), (16, 2)):
                write_diagnostics(root, networks, self.buffer, "cpu", games, steps, samples=2)
            reports = [json.loads(line) for line in (root / "diagnostics.jsonl").read_text().splitlines()]
            self.assertEqual([row["games_played"] for row in reports], [8, 16])
            self.assertEqual([row["training_steps"] for row in reports], [1, 2])


if __name__ == "__main__":
    unittest.main()
