import unittest

from training.train_ppo import MAPS, TrainConfig, configuration, parser
from training.validate_ippo import HOLDOUT, SELECTION, breakdown, check_games, rank


class SelectionTests(unittest.TestCase):
    def test_selection_and_holdout_disjoint_paired_and_balanced(self):
        seeds = set(range(900, 906))
        for start, pairs in (SELECTION, HOLDOUT):
            window = set(range(start, start + pairs))
            self.assertFalse(seeds & window)
            self.assertLess(max(window), 1000)
            seeds |= window
            games = [dict(seed=start+i, map=MAPS[i%3], side=side, result="win" if side == "A" else "timeout",
                          opponent="rule", ticks=10, terrain_collisions=0, base_hp_swing=0,
                          **{"return": 25 if side == "A" else 0})
                     for i in range(pairs) for side in "AB"]
            check_games(games, (start, pairs))
            report = breakdown(games)
            self.assertEqual(report["overall"]["draws"], pairs)
            self.assertEqual(report["overall"]["timeouts"], pairs)
            self.assertEqual(report["overall"]["win_rate"], 0.5)
            self.assertEqual(report["overall"]["mean_return"], 12.5)
            self.assertEqual(report["sides"]["B"]["wins"], 0)
            for m in MAPS:
                self.assertEqual(report["maps"][m]["n_games"], pairs * 2 // 3)
            games[0]["seed"] = 1000
            with self.assertRaises(ValueError):
                check_games(games, (start, pairs))

    def test_rank_prioritizes_wins_then_fewer_losses_then_return(self):
        def candidate(rate, losses, reward):
            return {"selection": {"overall": {"win_rate": rate, "losses": losses,
                                              "mean_return": reward}}}

        self.assertGreater(rank(candidate(0.4, 5, 0)), rank(candidate(0.2, 2, 30)))
        self.assertGreater(rank(candidate(0.4, 2, 0)), rank(candidate(0.4, 3, 5)))
        self.assertGreater(rank(candidate(0.4, 2, 9)), rank(candidate(0.4, 2, 5)))

    def test_old_checkpoints_keep_original_reward(self):
        args = parser().parse_args(["--resume", "old.pt"])
        cfg = configuration(args, {"config": {"seed": 70}})
        self.assertEqual(cfg.progress_coef, 0.0)
        self.assertEqual(cfg.seed, 70)
        for invalid in (float("nan"),  -0.2):
            with self.assertRaises(ValueError):
                TrainConfig(progress_coef=invalid)
