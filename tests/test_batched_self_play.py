"""Check independent batched trees and replay updates per game group."""

import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from muzero.game import load_go_game
from test_muzero import small_networks
from test_replay_persistence import completed_game
import train


class BatchedSelfPlayTests(unittest.TestCase):
    def setUp(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous_threads)

    def test_batched_search_matches_independent_searches(self):
        torch.manual_seed(7)
        networks = small_networks()
        game = load_go_game()
        histories = []
        for opening in ([], [0], [8, 72]):
            state = game.new_initial_state()
            states = [state.clone()]
            for action in opening:
                state.apply_action(action)
                states.append(state.clone())
            histories.append(states)

        for explore in (False, True):
            sizes = {name: [] for name in networks}
            with contextlib.ExitStack() as hooks:
                for name, network in networks.items():
                    hooks.enter_context(network.register_forward_pre_hook(
                        lambda module, args, name=name: sizes[name].append(args[0].shape[0])))
                batched = train.batched_search(
                    networks, histories, 16, "cpu", [random.Random(i) for i in range(3)], explore)
            self.assertEqual(sizes["representation"], [3])
            self.assertEqual(sizes["dynamics"], [3] * 16)
            self.assertEqual(sizes["prediction"], [3] * 17)
            for i, (action, policy) in enumerate(batched):
                expected_action, expected_policy = train.search(
                    networks, histories[i], 16, "cpu", random.Random(i), explore)
                self.assertEqual(action, expected_action)
                self.assertTrue(torch.equal(policy, expected_policy))
                self.assertAlmostEqual(policy.sum().item(), 1)
                for occupied in (set(range(82)) - set(histories[i][-1].legal_actions())):
                    self.assertEqual(policy[occupied].item(), 0)

    def test_finished_games_leave_inference_batch(self):
        batch_sizes = []

        def choose(networks, histories, simulations, device, rngs):
            batch_sizes.append(len(histories))
            # One game ends in two passes; the other two need a third move.
            actions = [81, 0, 8] if len(batch_sizes) == 1 else [81] * len(histories)
            return [(action, torch.nn.functional.one_hot(torch.tensor(action), 82).float())
                    for action in actions]

        with patch("train.batched_search", side_effect=choose):
            histories = train.play_games(small_networks(), load_go_game(), 2, "cpu", random.Random(7), 3)
        self.assertEqual(batch_sizes, [3, 3, 2])
        self.assertEqual([len(history.actions) for history in histories], [2, 3, 3])
        for history in histories:
            state = load_go_game().new_initial_state()
            for i, action in enumerate(history.actions):
                self.assertIn(action, state.legal_actions())
                self.assertEqual(history.states[i].serialize(), state.serialize())
                state.apply_action(action)
            self.assertTrue(state.is_terminal())
            self.assertEqual(history.states[-1].serialize(), state.serialize())
            self.assertEqual(history.returns, state.returns())

    def test_grouped_training_checkpoints_and_resume(self):
        with tempfile.TemporaryDirectory(dir=".venv", prefix="batch-train-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            common = ["--blocks", "0", "--channels", "4", "--unroll-steps", "1",
                      "--device", "cpu", "--checkpoint-every", "9", "--checkpoints-dir", str(root)]

            def generate(networks, game, simulations, device, rng, count):
                return [completed_game() for _ in range(count)]

            original_step = train.train_step
            with contextlib.redirect_stdout(io.StringIO()) as log, \
                    patch("train.play_games", side_effect=generate) as play, \
                    patch("train.train_step", wraps=original_step) as update:
                with patch.object(sys, "argv", ["train.py", *common, "--games", "19", "--warmup-games", "9"]):
                    train.main()
                self.assertEqual([call.args[-1] for call in play.call_args_list], [8, 1, 8, 8, 3])
                self.assertEqual(update.call_count, 12)
                for call in update.call_args_list:
                    self.assertEqual(call.args[2]["observations"].shape[0], 128)
                self.assertEqual(len({id(call.args[2]) for call in update.call_args_list}), 12)
            first_run = next(root.iterdir())
            self.assertEqual(sorted(p.name for p in first_run.glob("game_*.pt")),
                             ["game_000016.pt", "game_000019.pt"])
            checkpoint = torch.load(first_run / "game_000019.pt", weights_only=True)
            self.assertEqual(checkpoint["games_played"], 19)
            self.assertEqual(checkpoint["training_steps"], 12)
            self.assertEqual(checkpoint["config"]["updates_per_iteration"], 4)
            self.assertEqual(checkpoint["config"]["self_play_games"], 8)
            self.assertNotIn("updates_per_game", checkpoint["config"])
            self.assertEqual(len(torch.load(first_run / "replay_latest.pt", weights_only=True)["games"]), 28)
            self.assertIn("Games 17-19/19", log.getvalue())
            self.assertIn("eta=", log.getvalue())
            reports = [json.loads(line) for line in (first_run / "diagnostics.jsonl").read_text().splitlines()]
            self.assertEqual([report["games_played"] for report in reports], [0, 16, 19])
            self.assertEqual([report["training_steps"] for report in reports], [0, 8, 12])

            with contextlib.redirect_stdout(io.StringIO()), patch("train.play_games", side_effect=generate) as play:
                with patch.object(sys, "argv", ["train.py", *common, "--games", "21", "--warmup-games", "9",
                                                "--resume", str(first_run / "game_000019.pt"),
                                                "--updates-per-iteration", "2"]):
                    train.main()
                self.assertEqual([call.args[-1] for call in play.call_args_list], [2])
            second_run = next(path for path in root.iterdir() if path != first_run)
            resumed = torch.load(second_run / "game_000021.pt", weights_only=True)
            self.assertEqual(resumed["training_steps"], 14)
            self.assertEqual(resumed["games_played"], 21)
            config = json.loads((second_run / "config.json").read_text())
            self.assertEqual(config["starting_replay_games"], 28)
            self.assertEqual(config["warmup_games_this_run"], 0)


if __name__ == "__main__":
    unittest.main()
