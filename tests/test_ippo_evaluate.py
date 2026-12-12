import json
import unittest
from unittest.mock import patch

import torch

from training.ippo.evaluate import evaluate
from training.skygrid_env import FEATURE_COUNT


class FixedPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def choose_actions(self, features, masks, deterministic):
        if self.training or torch.is_grad_enabled() or not deterministic:
            raise AssertionError("validation must use deterministic inference")
        return torch.zeros((len(features), 3), dtype=torch.long), None


class TwoTickGame:
    def __init__(self, executable):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def reset(self, seed, side, opponent, map_name):
        self.seed, self.map_name, self.tick = seed, map_name, 0
        hold = [1, 0, 0, 0, 0]
        obs = {"features": [0.] * FEATURE_COUNT, "move_mask": hold,
               "second_mask": [hold] + [[0] * 5] * 4, "attack_mask": hold + [0]}
        return {9: obs, 2: obs}, {}

    def step(self, actions):
        # Both units leave after the first step. The final team reward still counts.
        if set(actions) != ({9, 2} if self.tick == 0 else set()):
            raise AssertionError("wrong live agents")
        self.tick += 1
        done = self.tick == 2
        timeout = done and self.seed == 902
        outcome = {900: 1, 901: 2}.get(self.seed, 3)
        info = dict(tick=self.tick, map=self.map_name, outcome=outcome if done else 0,
                    terrain_collisions=0, enemy_hits=1, base_hp_swing=0, ally_blast_hits=0)
        return {}, 0.5 if done else 1.0, done and not timeout, timeout, info


class EvaluationTests(unittest.TestCase):
    @patch("training.ippo.evaluate.SkyGridEnv", TwoTickGame)
    def test_validation_split_and_team_statistics(self):
        model = FixedPolicy()
        before = torch.random.get_rng_state()
        report = evaluate(model, "unused", ["Canyon", "Plains"], ["random", "rule"], 100)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
        self.assertEqual(report["n_games"], 200)
        self.assertEqual((report["wins"], report["losses"], report["draws"]), (2, 2, 196))
        self.assertEqual(report["timeouts"], 2)
        self.assertEqual(report["mean_return"], 1.5)
        self.assertEqual(report["win_rate"], 0.01)
        games = report["games"]
        self.assertEqual(len({(g["map"], g["opponent"]) for g in games[:8]}), 4)
        for i, (a, b) in enumerate(zip(games[::2], games[1::2])):
            self.assertEqual((a["side"], b["side"]), ("A", "B"))
            self.assertEqual(a["seed"], 900 + i)
            self.assertEqual(a["enemy_hits"], 2)
            for field in ("map", "opponent", "seed"):
                self.assertEqual(a[field], b[field])

    def test_reject_out_of_split_and_restore_on_error(self):
        model = FixedPolicy()
        for start, length in ((899, 1), (999, 2), (900.5, 1), (1000, 1)):
            with self.assertRaisesRegex(ValueError, "validation seeds"):
                evaluate(model, "unused", ["Canyon"], ["rule"], length, start_seed=start)
        for pairs in (0, 101, 1.5, True):
            with self.assertRaises(ValueError):
                evaluate(model, "unused", ["Canyon"], ["rule"], pairs)
        with patch("training.ippo.evaluate.SkyGridEnv", side_effect=OSError("unavailable")):
            for mode in (False, True):
                model.train(mode)
                with self.assertRaises(OSError):
                    evaluate(model, "unused", ["Canyon"], ["rule"])
                self.assertEqual(model.training, mode)

    @patch("training.ippo.evaluate.SkyGridEnv", TwoTickGame)
    def test_disjoint_validation_window(self):
        report = evaluate(FixedPolicy(), "unused", ["Canyon"], ["rule"], 2, start_seed=998)
        self.assertEqual([game["seed"] for game in report["games"]], [998, 998, 999, 999])


if __name__ == "__main__":
    unittest.main()
