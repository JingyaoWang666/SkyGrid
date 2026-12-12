"""Check SkyGrid's conditional action distribution against enumerated probabilities."""

import math
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.ippo.model import ActorCritic, MASK_SIZE
from training.skygrid_env import FEATURE_COUNT


class ActorCriticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def setUp(self):
        torch.manual_seed(13)
        self.model = ActorCritic(hidden_size=16)
        self.features = torch.zeros(1, FEATURE_COUNT)
        self.mask = torch.zeros(1, MASK_SIZE, dtype=torch.bool)
        # Move 0 forces a stop. Move 2 offers three possibilities with
        # distinct probabilities. All other first moves have empty rows.
        weights = {0: 1, 2: 3, 5: 1, 15: 1, 16: 1, 18: 2, 30: 2, 35: 1}
        with torch.no_grad():
            bias = self.model.actor[-1].bias
            bias.fill_(1e4)  # Even very large *illegal* logits must never win.
            for index, weight in weights.items():
                self.mask[0, index] = True
                bias[index] = math.log(weight)
        self.probabilities = {
            (first, second, attack): pair_prob * attack_prob
            for first, second, pair_prob in [(0, 0, 1/4), (2, 0, 3/16), (2, 1, 3/16), (2, 3, 3/8)]
            for attack, attack_prob in [(0, 2/3), (5, 1/3)]
        }

    def test_exact_joint_probability_and_entropy(self):
        actions = torch.tensor(list(self.probabilities))
        expected = torch.tensor(list(self.probabilities.values()))
        n = len(actions)
        logp, entropy, values = self.model.evaluate_actions(
            self.features.expand(n, -1), self.mask.expand(n, -1), actions)
        torch.testing.assert_close(logp.exp(), expected)
        torch.testing.assert_close(logp.exp().sum(), torch.tensor(1.0))
        joint_entropy = -(expected * expected.log()).sum()
        torch.testing.assert_close(entropy, joint_entropy.expand(n))
        self.assertEqual(values.shape, (n,))

        # Even action 0, whose own second step is forced, must account for
        # entropy of the unchosen row conditioned on move 2.
        entropy[0].backward()
        grad = self.model.actor[-1].bias.grad
        self.assertTrue(grad.isfinite().all())
        self.assertGreater(grad[15:20].abs().sum().item(), 0)
        self.assertEqual(grad[~self.mask[0]].count_nonzero().item(), 0)
        self.assertTrue(all(p.grad is None for p in self.model.critic.parameters()))

    def test_sampling_and_ppo_rescoring(self):
        n = 1024
        x, mask = self.features.expand(n, -1), self.mask.expand(n, -1)
        actions, old_logp, old_values = self.model.act(x, mask)
        self.assertEqual(actions.dtype, torch.long)
        self.assertEqual(actions.shape, (n, 3))
        self.assertEqual(set(map(tuple, actions.tolist())), set(self.probabilities))
        self.assertFalse(old_logp.requires_grad or old_values.requires_grad)
        new_logp, _, values = self.model.evaluate_actions(x, mask, actions)
        torch.testing.assert_close(new_logp, old_logp)
        torch.testing.assert_close(values, old_values)
        greedy, _, _ = self.model.act(self.features, self.mask, deterministic=True)
        self.assertEqual(greedy.tolist(), [[2, 3, 0]])

    def test_forced_actions_and_empty_team(self):
        mask = torch.zeros_like(self.mask)
        mask[0, [0, 5, 30]] = True
        for n in (0, 1, 20):
            x, masks = self.features.expand(n, -1), mask.expand(n, -1)
            actions, logp, values = self.model.act(x, masks)
            self.assertEqual(actions.shape, (n, 3))
            self.assertEqual(actions.count_nonzero().item(), 0)
            self.assertEqual(logp.shape, (n,))
            self.assertEqual(values.shape, (n,))
            self.assertEqual(logp.count_nonzero().item(), 0)
            scores, entropy, _ = self.model.evaluate_actions(x, masks, actions)
            self.assertEqual(entropy.count_nonzero().item(), 0)
            (scores + entropy).sum().backward()
        self.assertTrue(all(p.grad.count_nonzero() == 0 for p in self.model.actor.parameters()))

    def test_mixed_units_share_weights_but_not_observations_or_masks(self):
        model = ActorCritic()
        features = torch.randn(3, FEATURE_COUNT)
        masks = torch.zeros(3, MASK_SIZE, dtype=torch.bool)
        masks[0, [0, 2, 5, 15, 16, 30]] = True
        masks[1, [0, 1, 5, 10, 30, 31, 32, 33, 34]] = True
        masks[2, [0, 4, 5, 25, 30, 35]] = True
        actions = torch.tensor([[2, 1, 0], [1, 0, 4], [4, 0, 5]])
        self.assertEqual(model.actor(features).shape, (3, 36))
        batched = model.evaluate_actions(features, masks, actions)
        for i in range(3):
            single = model.evaluate_actions(features[i:i+1], masks[i:i+1], actions[i:i+1])
            for vector, value in zip(batched, single):
                torch.testing.assert_close(vector[i:i+1], value, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(model.value(features), batched[2])

    def test_stable_log_prob_and_gradients(self):
        with torch.no_grad():
            bias = self.model.actor[-1].bias
            bias[0] = bias[16] = 1e4
            bias[2] = bias[15] = -1e4
        logp, entropy, value = self.model.evaluate_actions(
            self.features, self.mask, torch.tensor([[2, 0, 5]]))
        self.assertTrue(logp.isfinite().all() and entropy.isfinite().all())
        self.assertLess(logp.item(), -39000)
        (logp + entropy + value).sum().backward()
        for param in self.model.parameters():
            self.assertTrue(param.grad.isfinite().all())

    def test_invalid_masks(self):
        for indices in ([0, 2], [15, 16, 18], [30, 35]):
            mask = self.mask.clone()
            mask[0, indices] = False
            with self.assertRaisesRegex(ValueError, "empty action mask"):
                self.model.act(self.features, mask)
        with self.assertRaises(ValueError):
            self.model.act(self.features, self.mask[:, :-1])
        with self.assertRaises(ValueError):
            self.model.act(self.features, self.mask.float())


if __name__ == "__main__":
    unittest.main(verbosity=2)
