"""Verify centralized value estimation and strictly local policy execution."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.ippo.model import ActorCritic, MASK_SIZE
from training.skygrid_env import FEATURE_COUNT, GLOBAL_STATE_COUNT


class CentralizedCriticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(41)
        self.model = ActorCritic(16, centralized=True)
        self.local = torch.randn(3, FEATURE_COUNT)
        self.states = torch.rand(3, GLOBAL_STATE_COUNT)
        self.masks = torch.zeros(3, MASK_SIZE, dtype=torch.bool)
        self.masks[0, [0, 2, 5, 15, 18, 30]] = True
        self.masks[1, [0, 1, 5, 10, 30, 31, 32, 33, 34]] = True
        self.masks[2, [0, 4, 5, 25, 30, 35]] = True

    def test_local_execution_does_not_call_critic(self):
        ippo = ActorCritic(16)
        ippo.actor.load_state_dict(self.model.actor.state_dict())
        self.assertFalse(ippo.centralized)
        self.assertEqual(ippo.actor[0].in_features, FEATURE_COUNT)
        self.assertEqual(ippo.critic[0].in_features, FEATURE_COUNT)
        self.assertEqual(self.model.actor[0].in_features, FEATURE_COUNT)
        self.assertEqual(self.model.critic[0].in_features, FEATURE_COUNT + GLOBAL_STATE_COUNT)
        with patch.object(self.model.critic, "forward", side_effect=AssertionError("critic ran")):
            for greedy in (False, True):
                torch.manual_seed(5)
                chosen, score = self.model.choose_actions(self.local, self.masks, greedy)
                self.assertFalse(score.requires_grad)
                torch.manual_seed(5)
                expected, expected_score, _ = ippo.act(self.local, self.masks, greedy)
                self.assertTrue(torch.equal(chosen, expected))
                torch.testing.assert_close(score, expected_score, atol=0, rtol=0)
        with self.assertRaises(TypeError):
            self.model.choose_actions(self.local, self.masks, global_states=self.states)

    def test_only_values_change_when_global_state_changes(self):
        # Wire one path from both inputs to verify concatenation order explicitly.
        critic = self.model.critic
        with torch.no_grad():
            for parameter in critic.parameters():
                parameter.zero_()
            critic[0].weight[0, 0] = 1
            critic[0].weight[0, FEATURE_COUNT] = 2
            critic[2].weight[0, 0] = critic[4].weight[0, 0] = 1
        self.local[:, 0] = torch.tensor([0.1, 0.2, 0.3])
        outcomes = []
        for state in (torch.zeros_like(self.states), torch.ones_like(self.states)):
            torch.manual_seed(9)
            actions, old_logp, old_values = self.model.act(self.local, self.masks, global_states=state)
            logp, entropy, values = self.model.evaluate_actions(
                self.local, self.masks, actions, global_states=state)
            torch.testing.assert_close(values, (self.local[:, 0] + 2 * state[:, 0]).tanh().tanh())
            torch.testing.assert_close(values, old_values)
            torch.testing.assert_close(logp, old_logp)
            self.assertFalse(old_logp.requires_grad or old_values.requires_grad)
            outcomes.append((actions, logp, entropy))
        for before, after in zip(*outcomes):
            torch.testing.assert_close(before, after, atol=0, rtol=0)

    def test_gradients_are_separate(self):
        self.local.requires_grad_()
        self.states.requires_grad_()
        actions = torch.tensor([[2, 3, 0], [1, 0, 3], [4, 0, 5]])
        logp, entropy, values = self.model.evaluate_actions(
            self.local, self.masks, actions, global_states=self.states)
        (logp + 0.01 * entropy).sum().backward()
        self.assertTrue(all(p.grad is None for p in self.model.critic.parameters()))
        self.assertIsNone(self.states.grad)
        self.assertGreater(self.model.actor[0].weight.grad.abs().sum().item(), 0)
        self.model.zero_grad(set_to_none=True)
        self.local.grad = None
        values.sum().backward()
        self.assertTrue(all(p.grad is None for p in self.model.actor.parameters()))
        for gradient in (self.local.grad, self.states.grad, self.model.critic[0].weight.grad):
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_global_state_contract(self):
        actions = torch.zeros(3, 3, dtype=torch.long)
        for invalid in (None, self.states[0], self.states[:1], self.states[:, :-1],
                        self.states.double(), self.states.tolist()):
            with self.assertRaisesRegex(ValueError, "global_states"):
                self.model.value(self.local, global_states=invalid)
        with self.assertRaisesRegex(ValueError, "global_states"):
            self.model.act(self.local, self.masks)
        with self.assertRaisesRegex(ValueError, "global_states"):
            self.model.evaluate_actions(self.local, self.masks, actions)
        with self.assertRaisesRegex(ValueError, "local features"):
            self.model.value(self.local[:, :-1], global_states=self.states)
        ippo = ActorCritic(16)
        for method, args in ((ippo.value, ()), (ippo.act, (self.masks,)),
                             (ippo.evaluate_actions, (self.masks, actions))):
            with self.assertRaisesRegex(ValueError, "IPPO"):
                method(self.local, *args, global_states=self.states)

    def test_masked_actions_and_empty_teams(self):
        for _ in range(12):
            actions, _ = self.model.choose_actions(self.local, self.masks)
            for row, (first, second, attack) in zip(self.masks, actions.tolist()):
                self.assertTrue(row[first] and row[5 + 5 * first + second] and row[30 + attack])
        empty = self.model.act(self.local[:0], self.masks[:0], global_states=self.states[:0])
        self.assertEqual([tuple(t.shape) for t in empty], [(0, 3), (0,), (0,)])
        self.masks[0, 15:20] = False
        with self.assertRaisesRegex(ValueError, "empty action mask"):
            self.model.choose_actions(self.local, self.masks)


if __name__ == "__main__":
    unittest.main(verbosity=2)
