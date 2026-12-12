"""Regression checks for the archived benchmark. No game build or PyTorch needed."""

import csv
from hashlib import sha256
import io
from itertools import product
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.compare_policies import check_models, paired, parse_games, summarize, tables


MAPS = ("Canyon", "Plains", "Mountains")
ARCHIVE = ROOT / "training/results/benchmark-v1/games.csv"


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = ARCHIVE.read_bytes()
        cls.games = parse_games(cls.raw)

    def test_published_tables_and_models(self):
        metadata = json.loads((ARCHIVE.parent / "manifest.json").read_bytes())
        self.assertEqual(check_models(metadata["native"]), metadata["models"])
        outputs = tables(self.raw)
        self.assertEqual(set(outputs), set(metadata["csv_sha256"]))
        for name, raw in outputs.items():
            with self.subTest(name=name):
                self.assertEqual(raw, (ARCHIVE.parent / name).read_bytes())
                self.assertEqual(sha256(raw).hexdigest(), metadata["csv_sha256"][name])
        self.assertEqual(metadata["checks"]["ticks"], sum(r["ticks"] for r in self.games))

    def test_complete_schedule_and_numeric_columns(self):
        expected = set(product(range(1, 8), MAPS, range(1000, 1020), "AB"))
        self.assertEqual(len(self.games), 840)
        self.assertEqual({(g["group"], g["map"], g["seed"], g["side"]) for g in self.games},
                         expected)
        for game in self.games:
            for key in ("group", "seed", "ticks", "enemy_hits", "terrain_collisions",
                        "ally_blast_hits", "base_hp_swing", "own_hp", "opponent_hp"):
                self.assertIs(type(game[key]), int, key)
            self.assertIs(type(game["return"]), float)

    def test_group_counts_rates_and_means(self):
        # Wins, losses, all draws, timeouts, total ticks and total V1 reward.
        totals = {
            1: (0, 120, 0, 0, 11270, -2943.75),
            2: (53, 53, 14, 14, 75444, 3377.75),
            3: (95, 25, 0, 0, 22400, 2784.55),
            4: (71, 48, 1, 1, 31195, 1829.76),
            5: (20, 97, 3, 0, 11067, -1794.06),
            6: (0, 120, 0, 0, 9709, -2966.50),
            7: (16, 97, 7, 7, 38367, -547.12),
        }
        rows = summarize(self.games)
        self.assertCountEqual([r["group"] for r in rows], totals.keys())
        for row in rows:
            with self.subTest(group=row["group"]):
                wins, losses, draws, timeouts, ticks, reward = totals[row["group"]]
                self.assertEqual((row["map"], row["side"], row["games"]), ("All", "All", 120))
                self.assertEqual((row["wins"], row["losses"], row["draws"], row["timeouts"]),
                                 (wins, losses, draws, timeouts))
                self.assertEqual(row["simultaneous_draws"], draws - timeouts)
                self.assertAlmostEqual(row["win_rate"], wins / 120)
                self.assertAlmostEqual(row["loss_rate"], losses / 120)
                self.assertAlmostEqual(row["draw_rate"], draws / 120)
                self.assertAlmostEqual(row["mean_ticks"], ticks / 120)
                self.assertAlmostEqual(row["mean_return"], reward / 120)
                self.assertEqual(row["mean_terrain_collisions"], 0)

    def test_map_and_side_splits(self):
        for by_map, by_side in ((True, False), (False, True), (True, True)):
            rows = summarize(self.games, by_map=by_map, by_side=by_side)
            maps = MAPS if by_map else ("All",)
            sides = ("A", "B") if by_side else ("All",)
            self.assertCountEqual([(r["group"], r["map"], r["side"]) for r in rows],
                                  product(range(1, 8), maps, sides))
            for row in rows:
                self.assertEqual(row["games"], 120 // (len(maps) * len(sides)))
            ippo = {(r["map"], r["side"]): r["wins"] for r in rows if r["group"] == 3}
            if by_map and by_side:
                self.assertEqual(ippo["Mountains", "B"], 14)
            elif by_map:
                self.assertEqual(ippo["Mountains", "All"], 24)
            else:
                self.assertEqual(ippo["All", "B"], 50)

    def test_paired_win_rates_and_seed_direction(self):
        # IPPO wins, MAPPO wins, seeds ahead for IPPO, tied seeds, seeds ahead for MAPPO.
        # In group 5 the CSV candidate is MAPPO, so its losses are IPPO's wins.
        counts = {
            ("vs_rule", "All"): (95, 71, 14, 5, 1),
            ("vs_rule", "Canyon"): (34, 29, 7, 10, 3),
            ("vs_rule", "Plains"): (37, 40, 0, 17, 3),
            ("vs_rule", "Mountains"): (24, 2, 16, 4, 0),
            ("direct", "All"): (97, 20, 18, 0, 2),
            ("direct", "Canyon"): (31, 8, 12, 7, 1),
            ("direct", "Plains"): (34, 6, 15, 4, 1),
            ("direct", "Mountains"): (32, 6, 13, 7, 0),
        }
        # Break adjacency between sides and reverse one group's seeds to catch positional pairing.
        games = sorted(self.games, key=lambda g: (g["side"], -g["seed"] if g["group"] == 4
                                                  else g["seed"]))
        rows = paired(games)
        self.assertEqual(rows, paired(self.games))
        self.assertCountEqual([(r["comparison"], r["map"]) for r in rows], counts.keys())
        for row in rows:
            key = row["comparison"], row["map"]
            with self.subTest(key=key):
                ippo, mappo, ahead, tied, behind = counts[key]
                n = 120 if row["map"] == "All" else 40
                self.assertEqual(row["games_per_model"], n)
                self.assertAlmostEqual(row["ippo_rate"], ippo / n)
                self.assertAlmostEqual(row["mappo_rate"], mappo / n)
                self.assertAlmostEqual(row["delta_pp"], 100 * (ippo - mappo) / n)
                self.assertLessEqual(-100, row["lower95_pp"])
                self.assertLess(row["lower95_pp"], row["delta_pp"])
                self.assertLess(row["delta_pp"], row["upper95_pp"])
                self.assertLessEqual(row["upper95_pp"], 100)
                self.assertEqual((row["ippo_seeds"], row["tied_seeds"], row["mappo_seeds"]),
                                 (ahead, tied, behind))

    def test_rule_against_rule_mirrors_the_same_match(self):
        games = {(g["map"], g["seed"], g["side"]): g for g in self.games if g["group"] == 2}
        reverse = {"win": "loss", "loss": "win", "draw": "draw", "timeout": "timeout"}
        for name, seed in product(MAPS, range(1000, 1020)):
            a, b = games[name, seed, "A"], games[name, seed, "B"]
            self.assertEqual((a["ticks"], a["result"], a["own_hp"], a["opponent_hp"]),
                             (b["ticks"], reverse[b["result"]], b["opponent_hp"], b["own_hp"]))

    def test_reject_missing_and_duplicate_games(self):
        lines = self.raw.splitlines()
        for damaged in (lines[:-1], lines + [lines[1]], lines[:-1] + [lines[1]]):
            with self.subTest(lines=len(damaged)), self.assertRaises(ValueError):
                parse_games(b"\n".join(damaged) + b"\n")

    def _edited_csv(self, group, changes, *, seed=1000):
        rows = list(csv.DictReader(io.StringIO(self.raw.decode("utf-8"))))
        game = next(r for r in rows if r["group"] == str(group) and r["map"] == "Canyon"
                    and r["seed"] == str(seed) and r["side"] == "A")
        self.assertTrue(any(game[key] != str(value) for key, value in changes.items()))
        game.update(changes)
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        return output.getvalue().encode("utf-8")

    def _reject_edit(self, group, changes, *, seed=1000):
        edited = self._edited_csv(group, changes, seed=seed)
        with self.assertRaises(ValueError):
            parse_games(edited)

    def test_nonzero_collision_counts_and_penalty(self):
        # Archived games have no collisions. Introduce two and apply V1's -0.10 per collision.
        edited = self._edited_csv(1, {"terrain_collisions": 2, "return": -25.45})
        row = next(r for r in summarize(parse_games(edited)) if r["group"] == 1)
        self.assertAlmostEqual(row["mean_terrain_collisions"], 2 / 120)
        self.assertAlmostEqual(row["mean_return"], (-2943.75 - 0.2) / 120)

    def test_reject_invalid_reward_hp_or_tick(self):
        for changes in ({"return": "NaN"}, {"return": "inf"}, {"return": -25.24},
                        {"opponent_hp": 96}, {"own_hp": -1}, {"ticks": 0},
                        {"terrain_collisions": -1, "return": -25.15}):
            with self.subTest(changes=changes):
                self._reject_edit(1, changes)
        self._reject_edit(4, {"own_hp": 104, "base_hp_swing": 104, "return": 30.83})
        self._reject_edit(2, {"ticks": 1199}, seed=1014)  # Timeout before the tick limit.

    def test_reject_unpaired_or_mislabeled_games(self):
        self._reject_edit(2, {"ticks": 645})  # Individually valid, disagrees with the B replay.
        self._reject_edit(3, {"seed": 1020})
        self._reject_edit(4, {"side": "B"})
        self._reject_edit(5, {"opponent": "rule"})
        self._reject_edit(6, {"protocol": "scripted"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
