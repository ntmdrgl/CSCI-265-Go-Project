"""Search observers preserve self-play and render neural search explanations."""

from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import torch

from mcts.mcts_selfplay import resolve_checkpoint, visualize
from mcts.mcts_visualize import policy_histograms, puct_histogram
from muzero.game import load_go_game
from test_muzero import small_networks
from train import search


class SelfPlayVisualizationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        threads = torch.get_num_threads()
        torch.set_num_threads(2)
        self.addCleanup(torch.set_num_threads, threads)

    def test_observers_preserve_actions_policies_and_backup(self):
        networks = small_networks()
        states = [load_go_game().new_initial_state()]
        expected_action, expected_policy = search(networks, states, 8, "cpu", random.Random(4))
        events = []

        def initialized(index, root, value, priors):
            self.assertEqual(index, 0)
            self.assertEqual(root.visit_count, 1)
            self.assertAlmostEqual(root.value(), value)
            self.assertAlmostEqual(sum(priors.values()), 1, places=5)
            self.assertTrue(any(priors[a] != c.prior for a, c in root.children.items()))
            events.append("initialization")

        def selected(index, parent, action, child):
            self.assertIs(parent.children[action], child)
            events.append("selection")

        def iteration(index, number, root, path, value):
            self.assertEqual(root.visit_count, number + 1)
            self.assertIs(path[0], root)
            self.assertEqual(path[-1].visit_count, 1)
            self.assertAlmostEqual(path[-1].value(), value)
            self.assertEqual(sum(c.visit_count for c in root.children.values()), number)
            events.append(number)

        action, policy = search(networks, states, 8, "cpu", random.Random(4),
                                on_initialization=initialized,
                                on_selection=selected, on_iteration=iteration)
        self.assertEqual(action, expected_action)
        self.assertTrue(torch.equal(policy, expected_policy))
        self.assertEqual(events[0], "initialization")
        self.assertEqual([e for e in events if isinstance(e, int)], list(range(1, 9)))

    def test_checkpoint_selfplay_svg_has_all_panels_and_real_history(self):
        networks = small_networks()
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "game_002800.pt"
            checkpoint.touch()
            output = Path(folder) / "search.svg"
            from train import search as real_search
            with patch("mcts.mcts_selfplay.load_checkpoint", return_value=(
                    networks, {"training_komi": 7.0})), \
                    patch("mcts.mcts_selfplay.search", wraps=real_search) as observed:
                visualize(checkpoint, moves=2, simulations=4, iterations=2,
                          device="cpu", output=output)
            document = ET.parse(output)
            text = " ".join(document.getroot().itertext())
            for move in (1, 2):
                for caption in ("Initialization", "Iteration 1", "Iteration 2"):
                    self.assertIn(f"Move {move} / {caption}", text)
                self.assertIn(f"Move {move}: played", text)
            self.assertNotIn("/ Iteration 3", text)
            self.assertIn("Network root value", text)
            self.assertIn("Network leaf value", text)
            self.assertEqual(text.count("Prediction network policy (before noise)"), 2)
            self.assertEqual(text.count("Policy after root noise"), 2)
            self.assertEqual(text.count("After MCTS: visits / total visits"), 2)
            self.assertEqual(text.count("Initial PUCT / first selected move"), 2)
            self.assertEqual(text.count("PUCT / selectable moves"), 4)
            self.assertNotIn("PUCT selection / depth", text)
            self.assertEqual(len(observed.call_args_list[1].args[1]), 2)
            self.assertEqual(len(observed.call_args_list[1].args[1][-1].history()), 1)

    def test_explicit_missing_checkpoint_has_clear_error(self):
        with self.assertRaisesRegex(ValueError, "Checkpoint not found"):
            resolve_checkpoint("missing-checkpoint.pt")

    def test_start_move_preserves_history_random_stream_and_move_labels(self):
        networks = small_networks()
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "game_002800.pt"
            checkpoint.touch()
            output = Path(folder) / "search.svg"
            trajectories = []
            for start_move, moves in ((1, 4), (3, 2)):
                seen = []

                def record(networks, history, simulations, device, rng, **kwargs):
                    seen.append(([s.serialize() for s in history], rng.getstate()))
                    return search(networks, history, simulations, device, rng, **kwargs)

                with patch("mcts.mcts_selfplay.load_checkpoint", return_value=(
                        networks, {"training_komi": 7.0})), \
                        patch("mcts.mcts_selfplay.search", side_effect=record):
                    visualize(checkpoint, start_move=start_move, moves=moves,
                              simulations=4, iterations=2, seed=4, device="cpu", output=output)
                trajectories.append(seen)
            self.assertEqual(trajectories[0], trajectories[1])
            text = " ".join(ET.parse(output).getroot().itertext())
            self.assertIn("Move 3 / Initialization", text)
            self.assertIn("Move 4: played", text)
            self.assertNotIn("Move 1 /", text)
            self.assertNotIn("Move 2 /", text)

    def test_start_after_game_end_preserves_existing_svg(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "game_002800.pt"
            checkpoint.touch()
            output = Path(folder) / "search.svg"
            output.write_text("existing SVG", encoding="utf-8")
            with patch("mcts.mcts_selfplay.load_checkpoint", return_value=(
                    None, {"training_komi": 7.0})), \
                    patch("mcts.mcts_selfplay.search", return_value=(81, None)):
                with self.assertRaisesRegex(ValueError, "Game ended after 2 moves"):
                    visualize(checkpoint, start_move=3, device="cpu", output=output)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing SVG")

    def test_start_move_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "start-move"):
            visualize(start_move=0)

    def test_histogram_scale_zero_bars_and_raw_probabilities(self):
        labels = {0: "A1", 1: "B1", 2: "pass"}
        for before, after, scale in (({0: .6, 1: .4}, {0: .3, 1: .7}, "linear"),
                                      ({0: .9999, 1: .0001}, {0: 1.0}, "log")):
            noisy = {0: .75 * before[0] + .125, 1: .75 * before[1] + .125}
            svg, height = policy_histograms(before, noisy, after, labels, 2100, selected=0)
            root = ET.fromstring(f'<svg>{svg}</svg>')
            text = " ".join(root.itertext())
            self.assertEqual(text.count(f"Probability ({scale} scale"), 3)
            self.assertGreater(height, 0)
            bars = root.findall("rect")
            expected = [p for policy in (before, noisy, after) for p in policy.values() if p > 0]
            self.assertEqual([float(bar.attrib['data-probability']) for bar in bars], expected)
            self.assertTrue(all(float(bar.attrib['height']) > 0 for bar in bars))
            self.assertTrue(all(bar.attrib['data-action'] != '2' for bar in bars))

    def test_puct_histogram_shows_all_candidates_and_actual_selected_tie(self):
        scores = {0: .5, 1: 1.25, 2: 1.25, 3: 0}
        labels = {0: 'A1', 1: 'B1', 2: 'C1', 3: 'pass'}
        svg, height = puct_histogram(scores, labels, 2, 500, 'PUCT / selectable moves')
        root = ET.fromstring(f'<svg>{svg}</svg>')
        bars = root.findall('rect')
        self.assertEqual([int(b.attrib['data-action']) for b in bars], [1, 2, 0, 3])
        self.assertEqual([float(b.attrib['data-score']) for b in bars], [1.25, 1.25, .5, 0])
        selected = [b for b in bars if b.attrib['data-selected'] == 'true']
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].attrib['data-action'], '2')
        self.assertEqual(selected[0].attrib['fill'], '#d97706')
        action_labels = [node.text for node in root.findall('text') if 'rotate(' in node.attrib.get('transform', '')]
        self.assertEqual(action_labels, ['C1'])
        self.assertTrue(all(0 <= float(b.attrib['height']) < height for b in bars))


if __name__ == "__main__":
    unittest.main()
