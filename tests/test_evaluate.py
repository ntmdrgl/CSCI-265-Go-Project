import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import random
import tempfile
import sys
import unittest
from unittest.mock import patch

import torch
import pyspiel

from evaluate import estimate_elo, evaluate, play_match, play_matches, plot_elo, select_checkpoints
from test_muzero import small_networks
from models.muzero import DynamicsNetwork, PredictionNetwork, RepresentationNetwork
from test_gnugo import fake_gnugo


class EloTests(unittest.TestCase):
    def test_two_fixed_references_and_independent_checkpoint_ratings(self):
        matches = []
        for opponent, wins in (("random", 64), ("gnugo", 36)):
            matches.extend({"black": "a", "white": opponent, "black_score": float(i < wins)}
                           for i in range(100))
        fixed = {"random": 0.0, "gnugo": 200.0}
        rows = {row["checkpoint"]: row for row in estimate_elo(["random", "gnugo", "a"], matches, fixed_ratings=fixed)}
        self.assertEqual(rows["random"]["elo"], 0)
        self.assertEqual(rows["gnugo"]["elo"], 200)
        self.assertAlmostEqual(rows["a"]["elo"], 100, delta=2)
        extra = [{"black": "b", "white": "gnugo", "black_score": 0.0}] * 100
        expanded = {row["checkpoint"]: row for row in estimate_elo(
            ["random", "gnugo", "a", "b"], matches + extra, fixed_ratings=fixed)}
        self.assertAlmostEqual(expanded["a"]["elo"], rows["a"]["elo"], places=3)

    def test_known_score_and_reference(self):
        matches = [
            {"black": "a", "white": "b", "black_score": 1.0 if i < 75 else 0.0}
            for i in range(100)
        ]
        ratings = {row["checkpoint"]: row for row in estimate_elo(["a", "b"], matches)}
        self.assertEqual(ratings["a"]["elo"], 0)
        self.assertAlmostEqual(ratings["b"]["elo"], -400 * math.log10(3), delta=15)
        self.assertEqual(ratings["b"]["wins"], 25)
        self.assertLess(ratings["b"]["elo_low"], ratings["b"]["elo"])
        self.assertGreater(ratings["b"]["elo_high"], ratings["b"]["elo"])

    def test_all_draws_and_unbeaten_player(self):
        matches = [{"black": "a", "white": "b", "black_score": 0.5}] * 20
        self.assertTrue(all(abs(row["elo"]) < 1e-6 for row in estimate_elo(["a", "b"], matches)))
        matches = [{"black": "a", "white": "b", "black_score": 0.0}] * 20
        ratings = estimate_elo(["a", "b"], matches)
        self.assertEqual(ratings[0]["checkpoint"], "b")
        self.assertTrue(math.isfinite(ratings[0]["elo"]))
        self.assertTrue(math.isfinite(ratings[0]["elo_high"]))


class TournamentTests(unittest.TestCase):
    def test_eight_batched_games_match_serial_results(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous_threads)
        networks = small_networks()
        with torch.no_grad():
            for parameter in networks.parameters():
                parameter.zero_()
            networks["prediction"].policy_head[-1].bias[81] = 100
        game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.0})
        specs = [(networks if i % 2 else None, None if i % 2 else networks,
                  [0, 80, 8, 72], i) for i in range(8)]
        sizes = []
        with networks["representation"].register_forward_pre_hook(
            lambda module, args: sizes.append(args[0].shape[0])
        ):
            batched = play_matches(specs, game, 2, torch.device("cpu"))
        self.assertGreater(max(sizes), 1)
        self.assertLessEqual(max(sizes), 8)
        serial = [play_match(black, white, game, opening, 2, torch.device("cpu"), seed)
                  for black, white, opening, seed in specs]
        for parallel, single in zip(batched, serial):
            for key in ("actions", "returns", "winner", "seed", "resignation"):
                self.assertEqual(parallel[key], single[key])

    def test_interval_selection_with_eight_game_checkpoints(self):
        with tempfile.TemporaryDirectory(dir=".venv", prefix="selection-eight-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            for number in range(8, 1609, 8):
                (root / f"game_{number:06d}.pt").touch()
            numbers = lambda interval: [int(path.stem[5:]) for path in select_checkpoints(root, interval)]
            # 500 and 1500 fall halfway between checkpoints: prefer the earlier one.
            self.assertEqual(numbers(500), [8, 496, 1000, 1496, 1608])
            self.assertEqual(numbers(512), [8, 512, 1024, 1536, 1608])
            self.assertEqual(numbers(10000), [8, 1608])
            # A spacing smaller than the save interval must not duplicate files.
            self.assertEqual(numbers(1), list(range(8, 1609, 8)))

    def test_selects_checkpoints_near_500_game_marks_and_both_ends(self):
        with tempfile.TemporaryDirectory(dir=".venv", prefix="selection-test-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            for game in range(50, 1501, 50):
                (root / f"game_{game:06d}.pt").touch()
            (root / "game_latest.pt").touch()
            (root / "replay_latest.pt").touch()
            selected = select_checkpoints(root)
            self.assertEqual([int(path.stem[5:]) for path in selected],
                             [50, 500, 1000, 1500])
            self.assertEqual(len(set(selected)), 4)
            self.assertEqual([int(path.stem[5:]) for path in select_checkpoints(root, 400)],
                             [50, 400, 800, 1200, 1500])
            irregular = root / "irregular"
            irregular.mkdir()
            for number in (56, 456, 504, 552, 952, 1008, 1456, 1504, 1600, 2000):
                (irregular / f"game_{number:06d}.pt").touch()
            self.assertEqual([int(path.stem[5:]) for path in select_checkpoints(irregular)],
                             [56, 504, 1008, 1504, 2000])
            self.assertEqual([int(path.stem[5:]) for path in select_checkpoints(irregular, 1000)],
                             [56, 1008, 2000])
            for invalid in (root / "missing", root / "game_000050.pt", root / "game_latest.pt"):
                with self.assertRaisesRegex(ValueError, "run directory"):
                    select_checkpoints(invalid)
            empty = root / "empty"
            empty.mkdir()
            with self.assertRaisesRegex(ValueError, "no game_"):
                select_checkpoints(empty)
            with self.assertRaisesRegex(ValueError, "positive"):
                select_checkpoints(root, 0)

    def test_random_player_uses_uniform_legal_moves_without_search(self):
        game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
        with patch("evaluate.batched_search", side_effect=AssertionError("Random player used MCTS")):
            result = play_match(None, None, game, [], 2, torch.device("cpu"), seed=7)
        state = game.new_initial_state()
        rng = random.Random(7)
        for action in result["actions"]:
            self.assertEqual(action, rng.choice(state.legal_actions()))
            state.apply_action(action)
        self.assertTrue(state.is_terminal())

    def test_complete_tournament_saves_replayable_results(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, previous_threads)
        # Keep temporary checkpoints inside the workspace for Windows cleanup.
        with tempfile.TemporaryDirectory(dir=".venv", prefix="elo-test-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            self.enterContext(fake_gnugo(root))
            checkpoints = root / "checkpoints"
            checkpoints.mkdir()
            for games, channels in ((50, 4), (100, 6), (200, 8)):
                networks = torch.nn.ModuleDict({
                    "representation": RepresentationNetwork(num_blocks=0, num_channels=channels),
                    "dynamics": DynamicsNetwork(num_blocks=0, num_channels=channels),
                    "prediction": PredictionNetwork(),
                }).eval()
                with torch.no_grad():
                    networks["prediction"](networks["representation"](torch.zeros(1, 17, 9, 9)))
                    for parameter in networks.parameters():
                        parameter.zero_()
                    networks["prediction"].policy_head[-1].bias[81] = 100
                torch.save({
                    "networks": networks.state_dict(),
                    "config": {"blocks": 0, "channels": channels},
                    "games_played": games,
                    "training_steps": games * 5,
                    "training_loss": 1.5,
                }, checkpoints / f"game_{games:06d}.pt")

            args = argparse.Namespace(
                run_dir=str(checkpoints), checkpoint_interval=500, games_per_pair=10, simulations=2, parallel_games=8,
                opening_moves=4, seed=7, device="cpu", output_dir=str(root / "results"),
                komi=7.0, gnugo_executable=sys.executable, gnugo_level=10, gnugo_timeout=10,
            )
            with contextlib.redirect_stdout(io.StringIO()), patch(
                "train.add_exploration_noise", side_effect=AssertionError("Evaluation added noise")
            ):
                output = evaluate(args)
            matches = [json.loads(line) for line in (output / "matches.jsonl").read_text().splitlines()]
            openings = json.loads((output / "openings.json").read_text())
            metadata = json.loads((output / "checkpoints.json").read_text())
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(output.parent.name, checkpoints.name)
            self.assertEqual(config["run"], checkpoints.name)
            self.assertTrue((output / "elo_vs_training_steps.png").read_bytes().startswith(b"\x89PNG"))
            svg = (output / "elo_vs_training_steps.svg").read_text(encoding="utf-8")
            self.assertIn("Training steps (optimizer updates)", svg)
            self.assertIn("Random policy (0 Elo)", svg)
            with (output / "ratings.csv").open(newline="") as file:
                ratings = list(csv.DictReader(file))
            plot_data = json.loads((output / "elo_vs_training_steps.json").read_text())
            self.assertEqual(plot_data["reference"], {"checkpoint": "random", "elo": 0})
            self.assertEqual(plot_data["x_field"], "training_steps")
            self.assertFalse(plot_data["mock"])
            self.assertEqual(len(plot_data["ratings"]), len(ratings))
            for saved, csv_row in zip(plot_data["ratings"], ratings):
                self.assertEqual(saved["checkpoint"], csv_row["checkpoint"])
                for key in ("elo", "elo_low", "elo_high"):
                    self.assertEqual(saved[key], float(csv_row[key]))
                self.assertEqual(saved["training_steps"], int(csv_row["training_steps"]) if csv_row["training_steps"] else None)
            # Replot from JSON alone, without loading a checkpoint or engine.
            replotted = output / "replotted"
            replotted.mkdir()
            with patch("torch.load", side_effect=AssertionError("Replot loaded a checkpoint")):
                plot_elo(plot_data["ratings"], replotted, mock=plot_data["mock"])
            self.assertTrue((replotted / "elo_vs_training_steps.png").is_file())
            self.assertIn("GNU Go (level 10)", (replotted / "elo_vs_training_steps.svg").read_text())
            self.assertEqual(len(matches), 40)
            self.assertEqual(len(ratings), 4)
            for first, second in zip(matches[::2], matches[1::2]):
                self.assertEqual((first["black"], first["white"]), (second["white"], second["black"]))
                self.assertEqual(first["seed"], second["seed"])
                self.assertEqual(first["opening_id"], second["opening_id"])
            for match in matches:
                self.assertEqual(sum(player in ("random", "gnugo")
                                     for player in (match["black"], match["white"])), 1)
                self.assertEqual(match["actions"][:4], openings[match["opening_id"]])
                state = pyspiel.load_game("go", {"board_size": 9, "komi": 7.0}).new_initial_state()
                for action in match["actions"]:
                    self.assertIn(action, state.legal_actions())
                    state.apply_action(action)
                self.assertTrue(state.is_terminal())
                self.assertEqual(list(state.returns()), match["returns"])
                if not {"random", "gnugo"}.intersection((match["black"], match["white"])):
                    self.assertEqual(match["actions"][-2:], [81, 81])
            for row in ratings:
                self.assertEqual(int(row["games"]), 20)
                if row["checkpoint"] == "random":
                    self.assertEqual(float(row["elo"]), 0)
                    self.assertEqual(row["policy"], "uniform_legal_including_pass")
                    continue
                if row["checkpoint"] == "gnugo":
                    self.assertEqual(row["policy"], "gnugo_gtp")
                    self.assertEqual(row["gnugo_level"], "10")
                    self.assertEqual(float(row["elo"]), 431.0)
                    continue
                digest = hashlib.sha256(Path(row["checkpoint"]).read_bytes()).hexdigest()
                self.assertEqual(row["sha256"], digest)
                self.assertEqual(metadata[row["checkpoint"]]["sha256"], digest)
            self.assertEqual(config["reference_elo"], 0)
            self.assertEqual(config["reference"], "random")
            self.assertEqual(config["fixed_ratings"]["gnugo"], 431.0)
            self.assertFalse(config["root_noise"])
            self.assertEqual(config["temperature"], 0)
            self.assertIn("GNU Go (level 10)", svg)
            engine_info = json.loads((output / "gnugo.json").read_text())
            self.assertEqual(engine_info["version"], "fake-gnugo-3.8")
            self.assertEqual(engine_info["level"], 10)
            self.assertEqual(engine_info["rules"]["scoring"], "AREA")
            self.assertEqual(engine_info["executable_sha256"], hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest())
            commands = (root / "commands.txt").read_text().splitlines()
            self.assertIn("set_random_seed 7", commands)
            self.assertIn("set_random_seed 8", commands)

            # A single checkpoint still plays both references in both colors.
            single_run = root / "single"
            single_run.mkdir()
            (single_run / "game_000050.pt").write_bytes((checkpoints / "game_000050.pt").read_bytes())
            args.run_dir = str(single_run)
            args.games_per_pair = 2
            with contextlib.redirect_stdout(io.StringIO()):
                single_output = evaluate(args)
            single_matches = (single_output / "matches.jsonl").read_text().splitlines()
            self.assertEqual(len(single_matches), 4)
            self.assertNotEqual(single_output, output)
            self.assertEqual(single_output.parent.name, "single")


if __name__ == "__main__":
    unittest.main()
