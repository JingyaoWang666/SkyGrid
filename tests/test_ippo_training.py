"""End-to-end regression against an actual skygrid_env executable."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.ippo.checkpoint import file_hash, load_policy, read_checkpoint
from training.ippo.model import ActorCritic
from training.train_ppo import default_executable, parser, run
from training.validate_ippo import inspect_run


EXE = Path(os.environ.get("SKYGRID_ENV", default_executable()))


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@unittest.skipUnless(EXE.is_file(), "build skygrid_env or set SKYGRID_ENV")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        original_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, original_threads)
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def invoke(self, folder, *options):
        out = self.root / folder
        run(parser().parse_args(["--env", str(EXE), "--output", str(out), *map(str, options)]))
        return out

    def assert_same(self, a, b):
        if isinstance(a, torch.Tensor):
            self.assertTrue(torch.equal(a, b))
        elif isinstance(a, dict):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                self.assert_same(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for left, right in zip(a, b):
                self.assert_same(left, right)
        else:
            self.assertEqual(a, b)

    def test_real_update_reload_and_exact_resume(self):
        full = self.invoke("full", "--updates", 2, "--episodes-per-update", 1, "--save-every", 1,
                           "--hidden-size", 16, "--epochs", 2, "--seed", 37, "--eval-pairs", 1)
        initial = read_checkpoint(full / "update-000001.pt")
        final = read_checkpoint(full / "latest.pt")
        torch.manual_seed(37)
        untrained = ActorCritic(16).state_dict()
        for prefix in ("actor.", "critic."):
            self.assertTrue(any(not torch.equal(t, initial["model"][k])
                                for k, t in untrained.items() if k.startswith(prefix)))
        replay = self.invoke("resume", "--resume", full / "update-000001.pt",
                             "--updates", 2, "--eval-pairs", 1)
        self.assert_same(final, read_checkpoint(replay / "latest.pt"))
        row = records(full / "metrics.jsonl")[-1]
        repeated = records(replay / "metrics.jsonl")[0]
        for item in (row, repeated):
            item.pop("elapsed_seconds")
        self.assertEqual(row, repeated)
        self.assertGreater(row["optimizer_steps"], 0)
        self.assertEqual(row["games"][0]["side"], "B")
        self.assertEqual(row["games"][0]["terrain_collisions"], 0)
        self.assertEqual(row["episodes"], 2)
        model = load_policy(full / "latest.pt")
        self.assertFalse(model.training)
        self.assert_same(dict(model.state_dict()), final["model"])
        validation = self.invoke("eval", "--evaluate", full / "latest.pt", "--eval-pairs", 1)
        expected = records(full / "validation.jsonl")[-1]
        self.assertEqual(expected.pop("update"), 2)
        self.assertEqual(json.loads((validation / "evaluation.json").read_text()), expected)
        self.assertFalse((validation / "latest.pt").exists())
        paired = self.invoke("paired", "--evaluate", full / "latest.pt",
                             "--eval-pairs", 1, "--eval-start-seed", 930)
        games = json.loads((paired / "evaluation.json").read_text())["games"]
        self.assertEqual([(g["seed"], g["side"]) for g in games], [(930, "A"), (930, "B")])
        with self.assertRaisesRegex(ValueError, "standalone"):
            self.invoke("bad-seed", "--eval-start-seed", 930)
        with self.assertRaisesRegex(ValueError, "original training configuration"):
            self.invoke("invalid", "--resume", full / "latest.pt", "--hidden-size", 32)
        with self.assertRaisesRegex(ValueError, "not empty"):
            self.invoke("full")
        final["contract"]["feature_count"] = 559
        torch.save(final, self.root / "bad.pt")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            load_policy(self.root / "bad.pt")

    def test_validation_rejects_incomplete_training_or_changed_screening(self):
        folder = self.invoke("candidate", "--updates", 1, "--epochs", 1, "--eval-pairs", 6,
                             "--hidden-size", 8, "--progress-coef", 0.5)
        digest = file_hash(EXE)
        candidate = inspect_run(folder, digest)
        self.assertEqual(candidate["config"]["progress_coef"], 0.5)
        self.assertEqual(candidate["screening"]["n_games"], 12)
        self.assertEqual(candidate["sampled_games"]["n_games"], 6)
        with self.assertRaisesRegex(ValueError, "inconsistent simulator"):
            inspect_run(folder, "another build")
        metrics = folder / "metrics.jsonl"
        real_log = metrics.read_text()
        metrics.write_text("")
        with self.assertRaisesRegex(ValueError, "incomplete training"):
            inspect_run(folder, digest)
        metrics.write_text(real_log)
        (folder / "validation.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "screening history"):
            inspect_run(folder, digest)

    def test_failed_validation_does_not_lose_training(self):
        with patch("training.train_ppo.evaluate", side_effect=RuntimeError("validation failed")):
            with self.assertRaisesRegex(RuntimeError, "validation failed"):
                self.invoke("interrupted", "--updates", 1, "--episodes-per-update", 1,
                            "--epochs", 1, "--hidden-size", 8)
        directory = self.root / "interrupted"
        progress = read_checkpoint(directory / "latest.pt")["progress"]
        last = records(directory / "metrics.jsonl")[-1]
        self.assertEqual(progress, {key: last[key] for key in progress})
