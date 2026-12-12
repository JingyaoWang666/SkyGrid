"""A shuffled PPO minibatch must preserve the state paired with each decision."""

import unittest

import torch

from training.ippo.model import ActorCritic, MASK_SIZE
from training.ippo.optimizer import PPOConfig, make_optimizer, update
from training.skygrid_env import FEATURE_COUNT, GLOBAL_STATE_COUNT


class CentralizedUpdateTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(21)
        self.model = ActorCritic(16, centralized=True)
        self.cfg = PPOConfig(epochs=2, minibatch_size=3, target_kl=0)
        self.optimizer = make_optimizer(self.model, self.cfg)
        features = torch.randn(7, FEATURE_COUNT)
        features[:, 0] = torch.arange(7)
        states = torch.rand(7, GLOBAL_STATE_COUNT, requires_grad=True)
        masks = torch.ones(7, MASK_SIZE, dtype=torch.bool)
        actions, logp, values = self.model.act(features, masks, global_states=states)
        advantages = torch.arange(7, dtype=torch.float32) - 3
        self.batch = dict(features=features, global_states=states, masks=masks, actions=actions,
                          old_log_probs=logp, old_values=values, advantages=advantages,
                          returns=advantages + values)

    def test_minibatches_align_global_state_and_update_both_networks(self):
        visits = []

        def inspect_inputs(module, inputs):
            packed, = inputs
            rows = packed[:, 0].long()
            self.assertTrue(torch.equal(packed[:, :FEATURE_COUNT], self.batch["features"][rows]))
            self.assertTrue(torch.equal(packed[:, FEATURE_COUNT:], self.batch["global_states"][rows]))
            visits.extend(rows.tolist())

        handle = self.model.critic.register_forward_pre_hook(inspect_inputs)
        self.addCleanup(handle.remove)
        before = self.model.critic[0].weight[:, FEATURE_COUNT:].detach().clone()
        actor = self.model.actor[0].weight.detach().clone()
        stats = update(self.model, self.optimizer, self.batch, self.cfg)
        self.assertEqual(stats["optimizer_steps"], 6)
        self.assertEqual(stats["samples_processed"], 14)
        self.assertEqual(sorted(visits[:7]), list(range(7)))
        self.assertEqual(sorted(visits[7:]), list(range(7)))
        self.assertFalse(torch.equal(actor, self.model.actor[0].weight))
        self.assertFalse(torch.equal(before, self.model.critic[0].weight[:, FEATURE_COUNT:]))
        self.assertIsNone(self.batch["global_states"].grad)

    def test_missing_or_invalid_states_rejected_before_any_update(self):
        local = ActorCritic(16)
        with self.assertRaisesRegex(ValueError, "global_states"):
            update(local, make_optimizer(local, self.cfg), self.batch, self.cfg)
        states = self.batch.pop("global_states").detach()
        with self.assertRaisesRegex(ValueError, "global_states"):
            update(self.model, self.optimizer, self.batch, self.cfg)
        for bad in (states[:-1], states[:, 1:], states.double()):
            with self.assertRaisesRegex(ValueError, "global_states"):
                update(self.model, self.optimizer, {**self.batch, "global_states": bad}, self.cfg)
        states[0, 0] = torch.nan
        with self.assertRaises(FloatingPointError):
            update(self.model, self.optimizer, {**self.batch, "global_states": states}, self.cfg)
        self.assertFalse(self.optimizer.state)
