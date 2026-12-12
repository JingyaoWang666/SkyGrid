"""Central values must be evaluated on the same decision frame as the local action."""

import os
from pathlib import Path
import unittest

import torch

from training.ippo.model import ActorCritic
from training.ippo.rollout import collect_batch, collect_episode
from training.skygrid_env import FEATURE_COUNT, GLOBAL_STATE_COUNT, MAX_TICKS, SkyGridEnv


class ChangingTeam:
    # ID 2 changes row, two units leave, then a new one follows a vacant tick.
    roster = [(29, 2), (2, 11), (2,), (), (23,), ()]
    position = {29: 1, 2: 2, 11: 3, 23: 4}

    def reset(self, timeout=False, **overrides):
        self.tick = 0
        self.timeout = timeout
        self.state = [0.] * GLOBAL_STATE_COUNT
        obs, info = self.frame()
        info.update(overrides)
        return obs, info

    def frame(self):
        ids = self.roster[self.tick]
        previous = self.roster[self.tick - 1] if self.tick else ()
        done = self.tick == 5
        t = self.tick + 1
        info = dict(seed=42, side="B", opponent="rule", map="Canyon",
                    new_agent_ids=sorted(set(ids) - set(previous)),
                    decision_tick=None if done else t, tick=self.tick,
                    outcome=(3 if self.timeout else 2) if done else 0,
                    terrain_collisions=0, enemy_hits=0, ally_blast_hits=0, base_hp_swing=0)
        # Reuse the backing list to detect delayed reads or aliased saved states.
        self.state[0] = t / MAX_TICKS
        self.state[4] = t / 8
        if ids:
            info["global_state"] = self.state
        observations = {}
        for unit in ids:
            local = [0.] * FEATURE_COUNT
            local[3] = self.position[unit] / 4
            local[7] = t / MAX_TICKS
            local[11] = (15 - t) / 23
            hold = [1, 0, 0, 0, 0]
            observations[unit] = dict(features=local, move_mask=hold,
                                      second_mask=[hold] + [[0] * 5] * 4, attack_mask=hold + [0])
        return observations, info

    def step(self, orders):
        if orders != {i: [0, 0, 0] for i in self.roster[self.tick]}:
            raise AssertionError("stale or missing unit order")
        self.tick += 1
        obs, info = self.frame()
        done = self.tick == 5
        return obs, float(self.tick), done and not self.timeout, done and self.timeout, info


class LocalProbe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(()))

    def act(self, features, masks):
        return (torch.zeros(len(features), 3, dtype=torch.long),
                torch.zeros(len(features)), features[:, 3] * 4 + self.bias)


class CentralProbe(LocalProbe):
    centralized = True

    def act(self, features, masks, *, global_states):
        actions, logp, local = super().act(features, masks)
        return actions, logp, local + global_states[:, 4] * 8


class MAPPORolloutTests(unittest.TestCase):
    def test_current_frame_and_identity_traces(self):
        for timeout in (False, True):
            with self.subTest(timeout=timeout):
                batch, metrics = collect_episode(
                    ChangingTeam(), CentralProbe(), dict(timeout=timeout), .5, .5, .25)
                self.assertEqual(metrics["result"], "timeout" if timeout else "win")
                self.assertEqual(metrics["empty_ticks"], 1)
                self.assertEqual(metrics["agents_seen"], 4)
                self.assertEqual(metrics["samples"], 6)
                self.assertEqual(metrics["return"], 15)
                self.assertEqual(metrics["training_bonus"], .5)
                state = batch["global_states"]
                self.assertEqual(state.shape, (6, GLOBAL_STATE_COUNT))
                self.assertEqual((8 * state[:, 4]).tolist(), [1, 1, 2, 2, 3, 5])
                torch.testing.assert_close(state[:, 0], batch["features"][:, 7])
                self.assertEqual(batch["old_values"].tolist(), [2, 3, 4, 5, 5, 9])
                # Only unit 2 can bootstrap across ticks 1 to 3.
                self.assertEqual(batch["advantages"].tolist(), [-.75, .3125, .25, -2.75, -2., -4.])
                self.assertFalse(any(x.requires_grad for x in batch.values()))

    def test_local_policy_does_not_receive_or_store_global_state(self):
        batch, _ = collect_episode(ChangingTeam(), LocalProbe(), {}, 1., 1.)
        self.assertNotIn("global_states", batch)
        self.assertEqual(batch["old_values"].tolist(), [1, 2, 2, 3, 2, 4])

    def test_invalid_state_rejected_before_simulation(self):
        for override in (dict(global_state=None), dict(global_state=[0.] * (GLOBAL_STATE_COUNT - 1)),
                         dict(global_state=[[0.] * GLOBAL_STATE_COUNT]),
                         dict(global_state=[float("inf")] * GLOBAL_STATE_COUNT),
                         dict(global_state=[float("nan")] * GLOBAL_STATE_COUNT),
                         dict(decision_tick=2)):
            game = ChangingTeam()
            with self.assertRaisesRegex(ValueError, "global_state"):
                collect_episode(game, CentralProbe(), override, 1., 1.)
            self.assertEqual(game.tick, 0)

    def test_real_critic_reproduces_collected_values(self):
        exe = Path(os.environ.get("SKYGRID_ENV", "build-rl/Release/skygrid_env.exe"))
        if not exe.is_file():
            self.skipTest("build skygrid_env or set SKYGRID_ENV")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = ActorCritic(16, centralized=True)
        cases = [dict(seed=42, side=side, map_name="Mountains") for side in "AB"]
        with SkyGridEnv(exe, include_global_state=True) as env:
            batch, games = collect_batch(env, model, cases, .99, .95)
        state = batch["global_states"]
        self.assertEqual(state.shape, (sum(g["samples"] for g in games), GLOBAL_STATE_COUNT))
        self.assertEqual([g["side"] for g in games], ["A", "B"])
        torch.testing.assert_close(state[:, 0], batch["features"][:, 7])
        with torch.no_grad():
            values = model.value(batch["features"], global_states=state)
        torch.testing.assert_close(values, batch["old_values"], atol=1e-5, rtol=1e-5)
