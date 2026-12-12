import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from training.ippo.curves import render


class CurveLabels(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.run_dir = Path(directory.name)
        self.metadata = self.run_dir / "run.json"
        row = {"update": 1, "games": [{"result": "win"}], "mean_return": 23.5,
               "ppo": {"value_loss": 0.4, "entropy": 1.5, "approx_kl": 0.002}}
        (self.run_dir / "metrics.jsonl").write_text(json.dumps(row), encoding="utf-8")

    def test_legacy_output_unchanged(self):
        legacy = render(self.run_dir)
        self.assertIn("<title>SkyGrid 共享参数 IPPO 训练曲线</title>", legacy)
        self.assertIn(">IPPO 训练曲线</text>", legacy)
        for metadata in ({}, {"contract": {}}, {"contract": {"algorithm": "ippo"}}):
            self.metadata.write_text(json.dumps(metadata), encoding="utf-8")
            self.assertEqual(render(self.run_dir), legacy)

    def test_mappo_titles_only(self):
        validation = {"update": 1, "n_games": 2, "wins": 1, "timeouts": 0, "mean_return": 3}
        (self.run_dir / "validation.jsonl").write_text(json.dumps(validation), encoding="utf-8")
        original = render(self.run_dir)
        self.metadata.write_text('{"contract":{"algorithm":"mappo"}}', encoding="utf-8-sig")
        result = render(self.run_dir)
        svg = ElementTree.fromstring(result)
        self.assertEqual(svg.findtext("{*}title"), "SkyGrid 集中式价值网络 MAPPO 训练曲线")
        self.assertEqual(svg.find(".//{*}text").text, "MAPPO 训练曲线")
        self.assertEqual(result.replace("集中式价值网络 MAPPO", "共享参数 IPPO")
                         .replace(">MAPPO 训练曲线", ">IPPO 训练曲线"), original)

    def test_unrecognized_contract_is_not_silently_labelled_ippo(self):
        for metadata in ([], {"contract": None}, {"contract": {"algorithm": "other"}}):
            self.metadata.write_text(json.dumps(metadata), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "run.json"):
                render(self.run_dir)


if __name__ == "__main__":
    unittest.main()
