"""Use only archived JSON and ZIP files. No training or model inference is needed."""

import csv
import io
import json
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training.training_history import training_history


RESULTS = ROOT / "training" / "results"


class TrainingHistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = training_history(RESULTS)

    def test_paired_archive_counts_and_csv(self):
        self.assertEqual(len(self.rows), 10)
        for algorithm, samples in (("ippo", 3226454), ("mappo", 3726538)):
            runs = [row for row in self.rows if row["algorithm"] == algorithm]
            self.assertEqual({r["group"] for r in runs},
                             {"reference", "tuned", "credit", "progress", "dense"})
            self.assertEqual(sum(r["updates"] for r in runs), 560)
            self.assertEqual(sum(r["episodes"] for r in runs), 3360)
            self.assertEqual(sum(r["samples"] for r in runs), samples)
            self.assertEqual([r["group"] for r in runs if r["selected"]], ["dense"])
        self.assertTrue(all(type(x) in (bool, str, int, float) for r in self.rows for x in r.values()))
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=self.rows[0].keys())
        writer.writeheader()
        writer.writerows(self.rows)
        self.assertEqual(len(list(csv.DictReader(io.StringIO(output.getvalue())))), 10)

    def test_selected_timings_and_unshaped_returns(self):
        ippo, mappo = [r for r in self.rows if r["selected"]]
        self.assertEqual((ippo["elapsed_seconds"], mappo["elapsed_seconds"]), (244.875, 416.25))
        self.assertEqual((ippo["best_update"], mappo["best_update"]), (80, 20))
        self.assertEqual((ippo["best_update_elapsed_seconds"], mappo["best_update_elapsed_seconds"]),
                         (241.875, 61.531))
        self.assertAlmostEqual(ippo["first10_train_mean_return"], -22.364)
        self.assertAlmostEqual(ippo["last10_train_mean_return"], 8.896666666666667)
        self.assertAlmostEqual(mappo["last10_train_mean_return"], 2.475666666666669)
        self.assertEqual((ippo["last10_train_win_rate"], mappo["last10_train_win_rate"]),
                         (30/60, 17/60))
        self.assertEqual((ippo["kl_stop_updates"], mappo["kl_stop_updates"]), (9, 7))
        self.assertEqual((ippo["validation_wins"], mappo["validation_wins"]), ("8|7|9|11", "9|8|7|5"))
        self.assertEqual(mappo["best_validation_win_rate"], 9/12)
        self.assertEqual(mappo["last_validation_win_rate"], 5/12)

    def _reject(self, member, edit, message):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("ippo-v1", "mappo-v1"):
                (root / name).mkdir()
                copyfile(RESULTS / name / "selection.json", root / name / "selection.json")
            copyfile(RESULTS / "ippo-v1/logs.zip", root / "ippo-v1/logs.zip")
            with ZipFile(RESULTS / "mappo-v1/logs.zip") as source, \
                    ZipFile(root / "mappo-v1/logs.zip", "w") as changed:
                for entry in source.namelist():
                    data = source.read(entry)
                    if entry == "task4-reference/" + member:
                        records = ([json.loads(line) for line in data.splitlines()]
                                   if member.endswith("jsonl") else json.loads(data))
                        edit(records)
                        data = ("\n".join(map(json.dumps, records)) if member.endswith("jsonl")
                                else json.dumps(records))
                    changed.writestr(entry, data)
            with self.assertRaisesRegex(ValueError, message):
                training_history(root)

    def test_rejects_unpaired_settings_and_scenarios(self):
        self._reject("run.json", lambda r: r.update(device="cuda"), "settings differ")
        self._reject("metrics.jsonl", lambda m: m[0]["games"][0].update(seed=445), "inconsistent seed")

    def test_rejects_partial_or_corrupted_logs(self):
        self._reject("metrics.jsonl", lambda m: m.pop(), "incomplete training")
        self._reject("metrics.jsonl", lambda m: m[4].update(samples=123), "training totals")
        self._reject("metrics.jsonl", lambda m: m[2].update(elapsed_seconds=0), "elapsed time")
        self._reject("metrics.jsonl", lambda m: m[1]["ppo"].update(entropy=float("nan")), "non-finite")
        self._reject("validation.jsonl", lambda v: v.pop(), "incomplete validation")
        self._reject("best.json", lambda b: b.update(update=20), "checkpoint disagrees")


if __name__ == "__main__":
    unittest.main(verbosity=2)
