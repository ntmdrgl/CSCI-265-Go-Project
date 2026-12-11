import contextlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyspiel
import torch

from muzero.game import DEFAULT_KOMI, load_go_game
from muzero.gnugo import GNUGoPlayer
from muzero.replay_buffer import GameHistory, ReplayBuffer


@contextlib.contextmanager
def fake_gnugo(root):
    """A stateful GTP subprocess that rejects duplicate or out-of-turn moves."""
    script = root / "fake_gtp.py"
    script.write_text('''import sys
import pyspiel

komi = 7.0
game = pyspiel.load_game("go", {"board_size": 9, "komi": komi})
state = game.new_initial_state()
generated = 0
for line in sys.stdin:
    with open(sys.argv[1], "a") as file:
        file.write(line)
    words = line.split()
    command = words[0]
    response = ""
    try:
        if command == "version":
            response = "fake-gnugo-3.8"
        elif command == "boardsize":
            assert words[1] == "9"
        elif command in ("komi", "clear_board"):
            if command == "komi":
                komi = float(words[1])
            game = pyspiel.load_game("go", {"board_size": 9, "komi": komi})
            state = game.new_initial_state()
            generated = 0
        elif command in ("kgs-genmove_cleanup", "play"):
            color = "B" if state.current_player() == 0 else "W"
            assert words[1].upper() == color, "out-of-turn move"
            legal = {state.action_to_string(state.current_player(), a).split()[-1].upper(): a
                     for a in state.legal_actions()}
            if command == "kgs-genmove_cleanup":
                action = min(legal.values()) if generated == 0 else 81
                generated += 1
                response = state.action_to_string(state.current_player(), action).split()[-1]
            else:
                action = legal[words[2].upper()]
            state.apply_action(action)
        elif command != "set_random_seed":
            raise ValueError("unknown command")
        print("= " + response + "\\n", flush=True)
    except Exception as error:
        print("? " + str(error) + "\\n", flush=True)
''', encoding="utf-8")
    original_popen = subprocess.Popen

    def launch(command, **kwargs):
        assert command[1:3] == ["--mode", "gtp"]
        assert "--chinese-rules" in command and "--simple-ko" in command
        assert command[command.index("--level") + 1] == "10"
        return original_popen(
            [sys.executable, "-u", str(script), str(root / "commands.txt")], **kwargs)

    with patch("muzero.gnugo.subprocess.Popen", side_effect=launch):
        yield


class GNUGoTests(unittest.TestCase):
    def test_missing_executable(self):
        with self.assertRaisesRegex(FileNotFoundError, "--gnugo-executable"):
            GNUGoPlayer("nonexistent-gnugo-executable", 10, "unused.log")

    def test_default_komi_and_replay_rescoring(self):
        self.assertEqual(DEFAULT_KOMI, 7.0)
        self.assertEqual(load_go_game().get_parameters()["komi"], 7.0)
        old_game = pyspiel.load_game("go", {"board_size": 9, "komi": 7.5})
        state = old_game.new_initial_state()
        states, actions = [state.clone()], []
        # Eight black stones, one white stone, and neutral remaining territory:
        # Black leads by 7 before komi, so 7.5 loses but 7.0 draws.
        for action in range(8):
            for move in (action, 80 if action == 0 else 81):
                state.apply_action(move)
                actions.append(move)
                states.append(state.clone())
        state.apply_action(81)
        actions.append(81)
        states.append(state.clone())
        self.assertEqual(state.returns(), [-1.0, 1.0])
        policies = [torch.ones(82) / 82 for _ in actions]
        buffer = ReplayBuffer(2, 2, 5)
        buffer.save_game(GameHistory(states, actions, policies, state.returns()))
        with tempfile.TemporaryDirectory(dir=".venv", prefix="komi-test-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            path = root / "replay.pt"
            buffer.save(path, 1)
            restored = ReplayBuffer(2, 2, 5)
            restored.load(path, load_go_game())
            self.assertEqual(restored.games[0].returns, [0.0, 0.0])
            self.assertEqual(torch.load(path, weights_only=True)["games"][0]["returns"], [-1.0, 1.0])

    def test_gtp_coordinates_and_process_cleanup(self):
        with tempfile.TemporaryDirectory(dir=".venv", prefix="gtp-test-") as folder:
            root = Path(folder).resolve()
            self.assertTrue(root.is_relative_to(Path.cwd().resolve()))
            with fake_gnugo(root):
                with GNUGoPlayer(sys.executable, 10, root / "engine.log", timeout=10) as engine:
                    state = load_go_game().new_initial_state()
                    engine.reset(load_go_game(), seed=7)
                    self.assertEqual(engine.choose_action(state), 0)
                    state.apply_action(0)
                    engine.play(state, 8)
                    state.apply_action(8)
                    self.assertEqual(engine.choose_action(state), 81)
                    with patch.object(engine, "command", return_value="J1"):
                        # J is the ninth column; Go coordinates skip I.
                        fresh = load_go_game().new_initial_state()
                        self.assertEqual(engine.choose_action(fresh), 8)
                    with patch.object(engine, "command", return_value="I1"):
                        with self.assertRaisesRegex(RuntimeError, "illegal"):
                            engine.choose_action(state)
                    with patch.object(engine, "command", return_value="resign"):
                        self.assertEqual(engine.choose_action(state), "resign")
                    with self.assertRaisesRegex(RuntimeError, "unknown command"):
                        engine.command("fail")
                self.assertIsNotNone(engine.process.poll())
            commands = (root / "commands.txt").read_text().splitlines()
            self.assertIn("komi 7.0", commands)
            self.assertIn("boardsize 9", commands)
            self.assertIn("set_random_seed 7", commands)
            self.assertIn("kgs-genmove_cleanup B", commands)
            self.assertFalse(any(command.startswith("genmove ") for command in commands))
            self.assertEqual(engine.metadata["move_command"], "kgs-genmove_cleanup")
            self.assertIn("play W j1", commands)


if __name__ == "__main__":
    unittest.main()
