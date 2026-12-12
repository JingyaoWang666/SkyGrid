"""Real-game MAPPO update, checkpoint compatibility and actor-only evaluation."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.check_ctde import compare_game
from training.ippo.checkpoint import MAPPO_CONTRACT, file_hash, load_policy, read_checkpoint
from training.ippo.evaluate import evaluate
from training.ippo.model import ActorCritic
from training.skygrid_env import FEATURE_COUNT, SkyGridEnv
from training.train_ppo import default_executable, parser, run
from training.validate_ppo import inspect_run

EXE = Path(os.environ.get("SKYGRID_ENV", default_executable()))


@unittest.skipUnless(EXE.is_file(), "build skygrid_env or set SKYGRID_ENV")
class MapTrainingTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def train(self, name, *options):
        folder = self.root / name
        run(parser().parse_args(["--env", str(EXE), "--output", str(folder), *map(str, options)]))
        return folder

    def test_global_and_local_protocols_agree_at_every_decision(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = ActorCritic(16, centralized=True).eval()
        with SkyGridEnv(EXE) as local, SkyGridEnv(EXE, include_global_state=True) as central:
            report = compare_game(model, local, central, 904, "B", "Plains")
        self.assertGreater(report["ticks"], 0)
        self.assertGreater(report["values_changed_when_global_zeroed"], 0)
        self.assertLessEqual(report["values_changed_when_global_zeroed"], report["decisions"])

    def test_exact_resume_and_local_execution(self):
        full = self.train("full", "--algorithm", "mappo", "--updates", 2, "--save-every", 1,
                          "--epochs", 1, "--episodes-per-update", 1, "--eval-pairs", 1,
                          "--hidden-size", 16, "--progress-coef", 0.5)
        checkpoint = full / "latest.pt"
        state = read_checkpoint(checkpoint)
        self.assertEqual(state["contract"], MAPPO_CONTRACT)
        self.assertEqual(state["progress"]["episodes"], 2)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(state["config"]["seed"])
            original = ActorCritic(16, centralized=True)
        self.assertFalse(torch.equal(state["model"]["actor.0.weight"], original.actor[0].weight))
        self.assertFalse(torch.equal(state["model"]["critic.0.weight"][:, FEATURE_COUNT:],
                                     original.critic[0].weight[:, FEATURE_COUNT:]))
        resumed = self.train("resume", "--resume", full / "update-000001.pt",
                             "--updates", 2, "--eval-pairs", 1)
        restored = read_checkpoint(resumed / "latest.pt")
        for key in ("model", "optimizer", "torch_rng"):
            torch.testing.assert_close(state[key], restored[key], rtol=0, atol=0)
        self.assertEqual(state["progress"], restored["progress"])
        model = load_policy(checkpoint)
        self.assertTrue(model.centralized)
        with patch.object(model.critic, "forward", side_effect=AssertionError("critic executed")), \
                patch("training.ippo.evaluate.SkyGridEnv", wraps=SkyGridEnv) as factory:
            actual = evaluate(model, EXE, state["config"]["maps"], ("rule",), 1)
        self.assertFalse(factory.call_args.kwargs.get("include_global_state", False))
        expected = json.loads((full / "validation.jsonl").read_text())
        self.assertEqual({"update": 2, **actual}, expected)
        with self.assertRaisesRegex(ValueError, "algorithm"):
            self.train("mismatch", "--algorithm", "ippo", "--resume", checkpoint)
        with self.assertRaisesRegex(ValueError, "algorithm"):
            self.train("bad-eval", "--algorithm", "ippo", "--evaluate", checkpoint)

    def test_selection_validates_algorithm_and_checkpoint(self):
        folder = self.train("map", "--algorithm", "mappo", "--updates", 1, "--episodes-per-update", 1,
                            "--epochs", 1, "--hidden-size", 12, "--eval-pairs", 6)
        digest = file_hash(EXE)
        self.assertEqual(inspect_run(folder, digest, "mappo")["screening"]["n_games"], 12)
        with self.assertRaisesRegex(ValueError, "algorithm"):
            inspect_run(folder, digest, "ippo")
        metrics = folder / "metrics.jsonl"
        row = json.loads(metrics.read_text())
        row["games"][0]["side"] = "B"
        metrics.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "scenario mismatch"):
            inspect_run(folder, digest, "mappo")
        state = read_checkpoint(folder / "best.pt")
        state["contract"]["global_state_count"] -= 1
        torch.save(state, self.root / "bad.pt")
        with self.assertRaisesRegex(ValueError, "incompatible"):
            read_checkpoint(self.root / "bad.pt")
