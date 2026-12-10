import contextlib
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyspiel
import torch

from muzero.replay_buffer import GameHistory, ReplayBuffer
import train


def completed_game(first_move=0):
    game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
    state = game.new_initial_state()
    states, actions, policies = [state.clone()], [first_move, 81, 81], []
    for action in actions:
        policy = torch.zeros(82)
        policy[action] = 1
        policies.append(policy)
        state.apply_action(action)
        states.append(state.clone())
    return GameHistory(states, actions, policies, state.returns())


class ReplayPersistenceTests(unittest.TestCase):
    def test_round_trip_and_replacement(self):
        with tempfile.TemporaryDirectory(dir=".venv", prefix="replay-test-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            path = root / "replay_latest.pt"
            buffer = ReplayBuffer(3, 2, 5)
            buffer.save_game(completed_game(0))
            buffer.save(path, games_played=1)
            buffer.save_game(completed_game(10))
            buffer.save(path, games_played=2)
            self.assertEqual([p.name for p in root.iterdir()], ["replay_latest.pt"])
            payload = torch.load(path, weights_only=True)
            self.assertEqual(set(payload["games"][0]), {"actions", "policies", "returns"})

            game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
            restored = ReplayBuffer(3, 2, 5)
            self.assertEqual(restored.load(path, game), 2)
            for original, loaded in zip(buffer.games, restored.games):
                self.assertEqual(original.actions, loaded.actions)
                self.assertEqual(original.returns, loaded.returns)
                self.assertEqual(
                    [s.serialize() for s in original.states],
                    [s.serialize() for s in loaded.states],
                )
                self.assertTrue(torch.equal(torch.stack(original.policies), torch.stack(loaded.policies)))
            random.seed(7)
            expected = buffer.sample_batch()
            random.seed(7)
            actual = restored.sample_batch()
            self.assertTrue(all(torch.equal(expected[key], actual[key]) for key in expected))

            smaller = ReplayBuffer(1, 4, 2)
            smaller.load(path, game)
            self.assertEqual(len(smaller), 1)
            self.assertEqual(smaller.games[0].actions, buffer.games[-1].actions)
            self.assertEqual(smaller.batch_size, 4)
            self.assertEqual(smaller.num_unroll_steps, 2)

    def test_train_restores_replay_and_skips_warmup(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous_threads)
        with tempfile.TemporaryDirectory(dir=".venv", prefix="resume-test-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            common = [
                "--simulations", "1", "--blocks", "0", "--channels", "4",
                "--batch-size", "2", "--self-play-games", "1", "--updates-per-iteration", "1", "--unroll-steps", "1",
                "--device", "cpu", "--checkpoint-every", "1", "--checkpoints-dir", str(root),
            ]
            history = completed_game()
            with contextlib.redirect_stdout(io.StringIO()), patch(
                "train.play_games", return_value=[history]
            ) as play:
                with patch.object(sys, "argv", ["train.py", *common, "--games", "2", "--warmup-games", "1", "--capacity", "2"]):
                    train.main()
                self.assertEqual(play.call_count, 3)
            first_run = next(root.iterdir())
            snapshot = torch.load(first_run / "replay_latest.pt", weights_only=True)
            self.assertEqual(snapshot["games_played"], 2)
            self.assertEqual(len(snapshot["games"]), 2)
            self.assertEqual(len(list(first_run.glob("game_*.pt"))), 2)

            with contextlib.redirect_stdout(io.StringIO()), patch(
                "train.play_games", return_value=[history]
            ) as play:
                with patch.object(sys, "argv", ["train.py", *common, "--games", "3", "--warmup-games", "5", "--capacity", "3",
                                                "--resume", str(first_run / "game_000002.pt")]):
                    train.main()
                self.assertEqual(play.call_count, 1)
            second_run = next(p for p in root.iterdir() if p != first_run)
            saved = torch.load(second_run / "replay_latest.pt", weights_only=True)
            self.assertEqual(saved["games_played"], 3)
            self.assertEqual(len(saved["games"]), 3)
            config = json.loads((second_run / "config.json").read_text())
            self.assertEqual(config["starting_replay_games"], 2)
            self.assertEqual(config["warmup_games_this_run"], 0)
            checkpoint = torch.load(second_run / "game_000003.pt", weights_only=True)
            self.assertEqual(checkpoint["training_steps"], 3)

            # An older checkpoint without a replay snapshot still resumes.
            legacy = root / "legacy"
            legacy.mkdir()
            torch.save(checkpoint, legacy / "game_000003.pt")
            with contextlib.redirect_stdout(io.StringIO()), patch(
                "train.play_games", return_value=[history]
            ) as play:
                with patch.object(sys, "argv", ["train.py", *common, "--games", "4", "--warmup-games", "1", "--capacity", "2",
                                                "--resume", str(legacy / "game_000003.pt")]):
                    train.main()
                self.assertEqual(play.call_count, 2)


if __name__ == "__main__":
    unittest.main()
