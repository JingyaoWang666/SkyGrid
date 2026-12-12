"""Track identities across dynamic teams, not across coincident batch indices."""

import unittest

import torch

from training.ippo.model import ActorCritic
from training.ippo.rollout import collect_episode, compute_gae, pack_observations, team_progress, training_cases
from training.skygrid_env import FEATURE_COUNT


def hold():
    row = [1, 0, 0, 0, 0]
    return {"features": [0.0] * FEATURE_COUNT, "move_mask": row,
            "second_mask": [row] + [[0] * 5] * 4, "attack_mask": row + [0]}


class DynamicTeam:
    """Two units leave, an empty frame follows, a different unit arrives."""

    def __init__(self, timeout):
        self.timeout = timeout
        self.ids = [[7, 2], [2], [], [12], []]

    def reset(self, **case):
        self.tick = 0
        return self.frame()

    def frame(self):
        ids = self.ids[self.tick]
        prev = self.ids[self.tick - 1] if self.tick else []
        info = dict(seed=2, side="B", map="Plains", opponent="rule", tick=self.tick,
                    new_agent_ids=sorted(set(ids) - set(prev)), terrain_collisions=0,
                    enemy_hits=0, ally_blast_hits=0, base_hp_swing=0,
                    outcome=(3 if self.timeout else 2) if self.tick == 4 else 0)
        return {i: hold() for i in ids}, info

    def step(self, actions):
        if actions != {i: [0, 0, 0] for i in self.ids[self.tick]}:
            raise AssertionError("missing or stale action")
        self.tick += 1
        observations, info = self.frame()
        done = self.tick == 4
        return observations, float(self.tick), done and not self.timeout, done and self.timeout, info


class RolloutTests(unittest.TestCase):
    def test_progress_ignores_new_and_removed_ids(self):
        def obs(x, y):
            o = hold()
            o["features"][11:13] = [x / 23, y / 13]
            return o

        before = {2: obs(4, -3), 7: obs(10, 1), 1: obs(22, 1)}
        after = {3: obs(1, 1), 7: obs(11, 1), 2: obs(3, -2)}
        self.assertEqual(team_progress(before, after), 1)
        self.assertEqual(team_progress(after, before), -1)
        self.assertEqual(team_progress(before, {}), 0)

    def test_bonus_only_enters_training_targets(self):
        class Game(DynamicTeam):
            def frame(self):
                obs, info = super().frame()
                for item in obs.values():
                    item["features"][11] = (8 - self.tick) / 23
                return obs, info

        model = ActorCritic(8)
        original, stats = collect_episode(Game(False), model, {}, 1., 1.)
        shaped, metrics = collect_episode(Game(False), model, {}, 1., 1., progress_coef=0.25)
        self.assertEqual(metrics.pop("training_bonus"), 0.25)
        self.assertEqual(stats, metrics)
        torch.testing.assert_close(shaped["returns"] - original["returns"],
                                   torch.tensor([0.25, 0.25, 0., 0.]))

    def test_gae_agent_order_changes_birth_and_death(self):
        # Step 1: ID 7 exits, 2 continues. Step 2: 9 joins before 2 in batch order.
        frames = [([7, 2], 1., [0.5, 2.]), ([9, 2], 3., [2., 1.]), ([2], 5., [4.])]
        # At t=2 for ID 2: delta = 3 + .5*4 - 1 = 4, A = 4 + .25*1.
        expected = [0.5, -0.5 + 0.25 * 4.25, 1., 4.25, 1.]
        torch.testing.assert_close(compute_gae(frames, 0.5, 0.5), torch.tensor(expected))
        values = compute_gae([([3], 2, [1]), ([], 9, []), ([3], 5, [0])], 1, 1)
        self.assertEqual(values.tolist(), [1, 5])

    def test_lifecycle_and_finite_horizon_bootstrap(self):
        model = ActorCritic(8)
        for timeout in (False, True):
            batch, game = collect_episode(DynamicTeam(timeout), model, {}, 1., 1.)
            self.assertEqual(game["return"], 10.0)
            self.assertEqual(game["result"], "timeout" if timeout else "win")
            self.assertEqual(game["agents_seen"], 3)
            self.assertEqual(game["empty_ticks"], 1)
            self.assertEqual(game["samples"], 4)
            self.assertEqual(batch["returns"].tolist(), [1., 3., 2., 4.])
            self.assertFalse(any(t.requires_grad for t in batch.values()))

    def test_input_order_no_id_no_global_state(self):
        first = hold()
        first["global_state"] = [99.] * 663
        first["features"][0] = 1.
        ids, x, masks = pack_observations({37: first, 2: hold()})
        self.assertEqual(ids, [37, 2])
        self.assertEqual(x.shape, (2, 639))
        self.assertEqual(x.sum(), 1.)
        self.assertEqual(x[0, 0], 1.)
        self.assertEqual(masks[0].nonzero().flatten().tolist(), [0, 5, 30])
        self.assertEqual(pack_observations({})[1].shape, (0, 639))

    def test_train_cases_replay_and_holdout(self):
        def cases(start, count):
            return list(training_cases(121, start, count, ("Canyon", "Plains"), ("rule", "random")))

        full = cases(0, 2000)
        self.assertEqual(cases(0, 3) + cases(3, 1997), full)
        self.assertTrue(all(0 <= c["seed"] < 900 for c in full))
        self.assertEqual(len({(c["side"], c["map_name"], c["opponent"]) for c in full[:8]}), 8)
        for a, b in zip(full[::2], full[1::2]):
            self.assertEqual({**a, "side": "B"}, b)
