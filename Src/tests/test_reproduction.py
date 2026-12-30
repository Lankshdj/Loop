"""CPU tests for paper statistics, configuration, and dispatch."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
import analyze
from common_tp import check_output_identity
from score_all_tp import expected_keys, summarize


class ReproductionTest(unittest.TestCase):
    def test_coverage_and_intersection(self):
        keys = sorted(expected_keys())
        left = {k: [1, 12, 0, 1, 1] for k in keys[3:]}
        right = {k: [int(i % 3 != 0), 10, i % 2, 1, 1] for i, k in enumerate(keys)}
        self.assertEqual(len(keys), 8720)
        report = summarize(left)
        self.assertEqual(report["missing"], keys[:3])
        self.assertEqual(report["macro_avg"], 1.0)
        for a, b, sign in [(left, right, 1), (right, left, -1)]:
            result = analyze.pair_stats(a, b, np.random.default_rng(12), 20)
            self.assertEqual(result["n_common"], 8717)
            self.assertAlmostEqual(sign * result["dL"], -2.0)
            self.assertAlmostEqual(
                result["dL"],
                sum(result[k]["contrib"] for k in ("qCC", "qWW", "qWC", "qCW")),
            )
            self.assertEqual(result["cc_eos"], result["sens"]["strict_eos"]["cc"])

    def test_reproducible_resampling(self):
        x = np.array([3.0, 10.0, 30.0])
        y = np.array([5.0, 9.0, 15.0])
        w = np.array([0.5, 0.25, 0.25])

        def run():
            return analyze.paired_test(x, y, w, np.random.default_rng(42), 301)

        self.assertEqual(run(), run())
        self.assertAlmostEqual(run()["rel_pct"], 100 * (w @ (y - x)) / (w @ x))

    def test_model_coverage(self):
        models = set(analyze.ALIASES.values()) | set(analyze.BASES)
        self.assertEqual(models, set(analyze.PAPER_MODELS))
        for pair in analyze.CONFIG["pairs"].values():
            self.assertTrue(set(pair) <= analyze.ALIASES.keys())
        for mode in ("shared", "expanded"):
            recipe = json.loads(
                (
                    ROOT / f"Config/Inkling-2-Mini-Base/{mode}_sft/recipe.json"
                ).read_text()
            )
            self.assertEqual(recipe["total_steps"], recipe["epochs"] * 409)
            self.assertEqual(recipe["paper_step"], 2045)
            self.assertEqual(recipe["lr_decay_steps"], 2454)

    def test_dispatch(self):
        def cmd(*args):
            return shlex.split(
                subprocess.check_output(
                    [
                        sys.executable,
                        str(ROOT / "Src/_common/evaluate.py"),
                        *args,
                        "--dry-run",
                    ],
                    text=True,
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            trained = (
                runs / "Ouro-1.4B-Base/expanded-norm/full/checkpoints/checkpoint-525"
            )
            trained.mkdir(parents=True)
            from unittest.mock import patch

            with patch.dict(os.environ, LOOP_CHECKPOINT_RUNS=str(runs)):
                self.assertIn(str(trained), cmd("o14", "expanded"))
                for tag in ("nb", "o14", "o26", "ink"):
                    self.assertIn(
                        "/custom checkpoint",
                        cmd(tag, "expanded", "--ckpt", "/custom checkpoint"),
                    )
                    score = cmd(tag, "shared", "--score", "--out-dir", tmp)
                    self.assertEqual(score[score.index("--model-dir") + 1], tmp)
            (runs / "manifest.json").write_text(
                json.dumps(dict(model_key="m", checkpoint=str(trained)))
            )
            check_output_identity(runs, "m", trained)
            with self.assertRaises(ValueError):
                check_output_identity(runs, "m", tmp)


if __name__ == "__main__":
    unittest.main()
