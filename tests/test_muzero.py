"""End-to-end regression checks; run with python -m unittest discover -s tests."""

import argparse
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyspiel
import torch

from models.muzero import (DynamicsNetwork, PredictionNetwork,
                           RepresentationNetwork, scale_hidden_state)
from muzero.encoding import encode_action, encode_board, encode_observations, encode_turn
from muzero.loss import muzero_loss
from muzero.replay_buffer import GameHistory, ReplayBuffer
from train import cached_action_planes, play_game, save_checkpoint, search, train_step


def small_networks():
    networks = torch.nn.ModuleDict({
        'representation': RepresentationNetwork(num_blocks=0, num_channels=4),
        'dynamics': DynamicsNetwork(num_blocks=0, num_channels=4),
        'prediction': PredictionNetwork(),
    }).eval()
    with torch.no_grad():
        networks['prediction'](networks['representation'](torch.zeros(1, 17, 9, 9)))
    return networks


class MuZeroTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.game = pyspiel.load_game('go', {'board_size': 9, 'komi': 7.5})

    def history(self):
        state = self.game.new_initial_state()
        states = [state.clone()]
        # Black places a stone; White and Black then pass.
        actions = [0, 81, 81]
        for action in actions:
            state.apply_action(action)
            states.append(state.clone())
        policies = [torch.nn.functional.one_hot(torch.tensor(a), 82).float()
                    for a in actions]
        return GameHistory(states, actions, policies, state.returns())

    def test_encoding_matches_actual_stones_turn_and_padding(self):
        history = self.history()
        initial, after_black = history.states[:2]
        self.assertEqual(encode_board(initial).count_nonzero().item(), 0)
        board = encode_board(after_black)
        self.assertEqual(board[0, 0, 0].item(), 1)
        self.assertEqual(board.count_nonzero().item(), 1)
        self.assertEqual(encode_turn(initial).sum().item(), 0)
        self.assertEqual(encode_turn(after_black).sum().item(), 81)
        observation = encode_observations(history.states, 1)
        self.assertEqual(tuple(observation.shape), (17, 9, 9))
        self.assertEqual(observation[:12].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(observation[14:16], board))
        for action in (0, 8, 9, 80):
            plane = encode_action(action)
            self.assertEqual(plane[0, action // 9, action % 9].item(), 1)
            self.assertEqual(plane.sum().item(), 1)
        self.assertEqual(encode_action(81).sum().item(), 0)

    def test_hidden_scaling_has_finite_values_and_gradients(self):
        for x in (torch.ones(2, 4, 9, 9), torch.randn(2, 4, 9, 9)):
            x.requires_grad_()
            scaled = scale_hidden_state(x)
            self.assertTrue(torch.isfinite(scaled).all())
            self.assertGreaterEqual(scaled.min().item(), 0)
            self.assertLessEqual(scaled.max().item(), 1)
            scaled.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_cached_action_planes_match_encoding(self):
        planes = cached_action_planes(torch.device('cpu'))
        self.assertEqual(tuple(planes.shape), (82, 1, 9, 9))
        self.assertEqual(planes.data_ptr(), cached_action_planes(torch.device('cpu')).data_ptr())
        for action in range(82):
            self.assertTrue(torch.equal(planes[action], encode_action(action)))

    def test_inference_self_play_can_feed_training(self):
        networks = small_networks()
        with torch.no_grad():
            for parameter in networks.parameters():
                parameter.zero_()
            networks['prediction'].policy_head[-1].bias[81] = 100
        history = play_game(networks, self.game, 2, 'cpu', random.Random(0))
        self.assertTrue(history.states[-1].is_terminal())
        self.assertTrue(history.policies[0].is_inference())
        buffer = ReplayBuffer(2, 2, num_unroll_steps=2)
        buffer.save_game(history)
        self.assertFalse(buffer.games[0].policies[0].is_inference())
        optimizer = torch.optim.SGD(networks.parameters(), lr=.01)
        loss = train_step(networks, optimizer, buffer.sample_batch(), 'cpu')
        self.assertTrue(math.isfinite(loss))

    def test_network_shapes_and_bounds(self):
        networks = small_networks()
        hidden = networks['representation'](torch.randn(2, 17, 9, 9))
        hidden = networks['dynamics'](hidden, torch.zeros(2, 1, 9, 9))
        policy, value = networks['prediction'](hidden)
        self.assertEqual(tuple(hidden.shape), (2, 4, 9, 9))
        self.assertEqual(tuple(policy.shape), (2, 82))
        self.assertEqual(tuple(value.shape), (2, 1))
        self.assertTrue((value.abs() <= 1).all())

    def test_search_masks_root_and_normalizes_visits(self):
        history = self.history()
        states = history.states[:2]
        action, policy = search(small_networks(), states, 8, 'cpu',
                                random.Random(7), explore=False)
        self.assertIn(action, states[-1].legal_actions())
        self.assertEqual(policy[0].item(), 0)  # Occupied by Black.
        self.assertAlmostEqual(policy.sum().item(), 1)
        self.assertTrue((policy >= 0).all())
        self.assertFalse(policy.requires_grad)

    def test_loss_gradient_scaling_and_terminal_policy_mask(self):
        logits = torch.zeros(1, 3, 82, requires_grad=True)
        values = torch.zeros(1, 3, 1, requires_grad=True)
        policy = torch.zeros_like(logits)
        policy[0, 0, 0] = 1  # Only the root has a policy target.
        loss = muzero_loss(logits, values, policy, torch.ones(1, 3), weight_decay=0)
        loss.backward()
        self.assertTrue(torch.allclose(values.grad.flatten(), torch.tensor([-2., -1., -1.])))
        self.assertEqual(logits.grad[:, 1:].count_nonzero().item(), 0)
        self.assertLess(logits.grad[0, 0, 0].item(), 0)

    def test_replay_training_and_checkpoint_roundtrip(self):
        buffer = ReplayBuffer(2, batch_size=2, num_unroll_steps=4)
        buffer.save_game(self.history())
        # Force unrolls across the final action and into padded states.
        with patch.object(buffer, 'sample_position', return_value=2):
            batch = buffer.sample_batch()
        self.assertEqual(tuple(batch['observations'].shape), (2, 17, 9, 9))
        self.assertEqual(tuple(batch['actions'].shape), (2, 4))
        self.assertEqual(tuple(batch['target_policy'].shape), (2, 5, 82))
        self.assertEqual(batch['target_policy'][:, 1:].count_nonzero().item(), 0)
        networks = small_networks()
        before = {name: parameter.detach().clone() for name, parameter in networks.named_parameters()}
        optimizer = torch.optim.SGD(networks.parameters(), lr=.01, momentum=.9)
        loss = train_step(networks, optimizer, batch, 'cpu')
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        for component in ('representation', 'dynamics', 'prediction'):
            parameters = list(networks[component].parameters())
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in parameters))
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters))
            self.assertTrue(any(not torch.equal(p, before[name])
                                for name, p in networks.named_parameters()
                                if name.startswith(component + '.')))
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(Path(directory), networks, optimizer, 3, 1,
                                   argparse.Namespace(blocks=0, channels=4), loss)
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            restored = small_networks()
            restored.load_state_dict(checkpoint['networks'])
            self.assertEqual(checkpoint['games_played'], 3)
            self.assertEqual(checkpoint['training_steps'], 1)
            for name, value in networks.state_dict().items():
                self.assertTrue(torch.equal(value, restored.state_dict()[name]))
            restored_optimizer = torch.optim.SGD(restored.parameters(), lr=.5, momentum=.9)
            restored_optimizer.load_state_dict(checkpoint['optimizer'])
            self.assertEqual(restored_optimizer.param_groups[0]['lr'], .01)


if __name__ == '__main__':
    unittest.main()
