"""Check the PPO objective against hand-computed likelihoods and gradients."""

import math
import unittest

import torch
from torch import nn

from training.ippo.model import ActorCritic
from training.ippo.optimizer import PPOConfig, make_optimizer, update
from training.skygrid_env import FEATURE_COUNT


class Probe(nn.Module):
    """At initialization every stored action has current log probability -2."""

    def __init__(self):
        super().__init__()
        self.actor = nn.Parameter(torch.zeros(()))
        self.critic = nn.Parameter(torch.zeros(()))
        self.seen = []

    def evaluate_actions(self, features, masks, actions):
        self.seen.extend(features[:, 0].long().tolist())
        logp = (self.actor - 2).expand(len(actions))
        return logp, torch.full_like(logp, 0.7), self.critic.expand_as(logp)


def batch(ratios):
    count = len(ratios)
    features = torch.zeros(count, FEATURE_COUNT)
    features[:, 0] = torch.arange(count)
    return dict(features=features, masks=torch.ones(count, 36, dtype=torch.bool),
                actions=torch.zeros(count, 3, dtype=torch.long),
                old_log_probs=-2 - torch.tensor(ratios).log(), old_values=torch.zeros(count),
                advantages=torch.arange(count, dtype=torch.float32), returns=torch.ones(count))


class OptimizerTests(unittest.TestCase):
    def test_shared_actor_learns_preferred_legal_action(self):
        # Exact two-action experiment: the same observation, opposite advantages.
        # Only move 0 and move 2 are available. Other heads have forced choices.
        torch.manual_seed(7)
        model = ActorCritic(16)
        inputs = torch.zeros(2, FEATURE_COUNT)
        masks = torch.zeros(2, 36, dtype=torch.bool)
        masks[:, [0, 2, 5, 15, 30]] = True
        actions = torch.tensor([[0, 0, 0], [2, 0, 0]])
        before, _, values = model.evaluate_actions(inputs, masks, actions)
        rewards = torch.tensor([-1., 1.])
        data = dict(features=inputs, masks=masks, actions=actions,
                    old_log_probs=before.detach(), old_values=values.detach(),
                    advantages=rewards, returns=rewards)
        config = PPOConfig(learning_rate=0.01, epochs=4)
        update(model, make_optimizer(model, config), data, config)
        after, _, _ = model.evaluate_actions(inputs, masks, actions)
        self.assertGreater(after[1].exp().item(), before[1].exp().item())
        self.assertLess(after[0].exp().item(), before[0].exp().item())

    def test_signed_surrogate_and_gradient(self):
        # Both clipped branches and both branches retaining the original ratio.
        data = batch([1.5, 0.5, 0.5, 1.5])
        data["advantages"] = torch.tensor([2., -2., 2., -2.])
        data["returns"] = torch.tensor([1., -1., 1., -1.])
        model = Probe()
        config = PPOConfig(epochs=1, target_kl=0)
        stats = update(model, torch.optim.SGD(model.parameters(), lr=0.1), data, config)
        self.assertAlmostEqual(stats["policy_loss"], -(1.2 - 0.8 + 0.5 - 1.5) / 4, places=6)
        self.assertAlmostEqual(stats["value_loss"], 0.5)
        self.assertAlmostEqual(stats["entropy"], 0.7, places=6)
        self.assertAlmostEqual(stats["approx_kl"], -math.log(0.75) / 2, places=6)
        self.assertEqual(stats["clip_fraction"], 1.)
        self.assertAlmostEqual(model.actor.item(), -0.1 * (1.5 - 0.5) / 4, places=6)

    def test_rollout_normalization_and_tail_minibatches(self):
        data = batch([0.9, 1., 1., 1., 1.1])
        model = Probe()
        config = PPOConfig(epochs=3, minibatch_size=2, target_kl=0)
        # Hold weights fixed so the expected objective is independent of permutations.
        stats = update(model, torch.optim.SGD(model.parameters(), lr=0.), data, config)
        self.assertAlmostEqual(stats["policy_loss"], -0.2 * math.sqrt(2) / 5, places=6)
        self.assertEqual(stats["optimizer_steps"], 9)
        self.assertEqual(stats["samples_processed"], 15)
        for start in range(0, 15, 5):
            self.assertCountEqual(model.seen[start:start+5], range(5))
        self.assertTrue(torch.equal(data["advantages"], torch.arange(5, dtype=torch.float32)))

    def test_one_sample_clips_gradients_and_updates_critic(self):
        model = Probe()
        config = PPOConfig(epochs=1, max_grad_norm=0.1)
        opt = make_optimizer(model, config)
        self.assertIsInstance(opt, torch.optim.Adam)
        self.assertEqual(opt.param_groups[0]["lr"], config.learning_rate)
        data = batch([1.])
        data["returns"] = torch.tensor([5.], requires_grad=True)
        stats = update(model, opt, data, config)
        self.assertTrue(all(math.isfinite(value) for value in stats.values()))
        self.assertAlmostEqual(stats["grad_norm"], 2.5)
        self.assertAlmostEqual(model.critic.grad.item(), -0.1, places=6)
        self.assertGreater(model.critic.item(), 0)
        self.assertIsNone(data["returns"].grad)

    def test_kl_guard_rejects_batch_before_backward(self):
        model = Probe()
        config = PPOConfig(target_kl=0.01)
        opt = make_optimizer(model, config)
        stats = update(model, opt, batch([2., 2.]), config)
        self.assertGreater(stats["approx_kl"], config.target_kl)
        self.assertEqual(stats["early_stop"], 1)
        self.assertEqual(stats["optimizer_steps"], 0)
        self.assertEqual(stats["samples_processed"], 0)
        self.assertFalse(opt.state)
        self.assertEqual(model.critic.item(), 0)

    def test_entropy_bonus_and_value_weight(self):
        class EntropyProbe(Probe):
            def evaluate_actions(self, features, masks, actions):
                logp, entropy, values = super().evaluate_actions(features, masks, actions)
                return logp, entropy + self.actor, values

        model = EntropyProbe()
        config = PPOConfig(epochs=1, value_coef=0.25, entropy_coef=0.2)
        # A normalized singleton has zero policy advantage, isolating both terms.
        update(model, torch.optim.SGD(model.parameters(), lr=0.1), batch([1.]), config)
        self.assertAlmostEqual(model.actor.item(), 0.02)
        self.assertAlmostEqual(model.critic.item(), 0.025)

    def test_nonfinite_inputs_objective_and_gradients(self):
        model = Probe()
        config = PPOConfig(epochs=1)
        opt = make_optimizer(model, config)
        data = batch([1., 1.])
        data["returns"][0] = torch.nan
        with self.assertRaises(FloatingPointError):
            update(model, opt, data, config)
        data["returns"][0] = 1
        data["old_log_probs"][0] = -1000
        with self.assertRaises(FloatingPointError):
            update(model, opt, data, config)
        model.critic.register_hook(lambda gradient: gradient * torch.nan)
        with self.assertRaises(RuntimeError):
            update(model, opt, batch([1., 1.]), config)
        self.assertFalse(opt.state)

    def test_invalid_config_or_batch(self):
        for key, value in (("learning_rate", 0), ("clip_ratio", 1), ("max_grad_norm", 0),
                           ("epochs", 1.5), ("minibatch_size", 0), ("target_kl", -1),
                           ("value_coef", float("nan")), ("entropy_coef", float("inf"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                PPOConfig(**{key: value})
        model = Probe()
        config = PPOConfig()
        opt = make_optimizer(model, config)
        with self.assertRaises(ValueError):
            update(model, opt, batch([]), config)
        data = batch([1., 1.])
        data["old_log_probs"] = data["old_log_probs"].view(-1, 1)
        with self.assertRaises(ValueError):
            update(model, opt, data, config)


if __name__ == "__main__":
    unittest.main()
