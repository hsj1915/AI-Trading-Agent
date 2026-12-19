import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from alphacue import runtime, strategy
from alphacue.device import check_gpu
from alphacue.entry import ballot, record, replay_votes, vote
from alphacue.runtime import BOUND, ROOT, gpu_profile


def row(code: str, value: float) -> dict:
    return dict(code=code, net=value, loss=10, score=value - 2.5, change=2, relative=0)


class EntryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [row("company1", 9), row("company2", 5), row("company3", -9)]

    def test_blind_vote(self) -> None:
        q, menu = ballot(self.rows)
        self.assertNotIn("company", q)
        self.assertIn("A 9.0 10.0 6.5 2.0 0.0", q)
        self.assertEqual(menu, "ABCW")
        answers = iter("ACB")
        out = vote(self.rows, lambda q, m: next(answers))
        self.assertEqual(out["votes"], ["company1"] * 3)
        self.assertEqual(out["code"], "company1")

    def test_position_bias_and_bad_responses(self) -> None:
        self.assertIsNone(vote(self.rows, lambda q, m: "A")["code"])
        self.assertIsNone(vote([], lambda q, m: "A")["code"])
        with self.assertRaises(ValueError):
            vote(self.rows, lambda q, m: "AB")
        with self.assertRaises(ValueError):
            vote(self.rows * 2, lambda q, m: "A")

    def test_retry_cached_by_content(self) -> None:
        frames = {"day": dict(slate={"24": self.rows, "30": [row("company1", 99)]})}
        answers = record(frames, lambda q, m: "A" if "99.0" in q else "W")
        decisions = replay_votes(frames, answers)["day"]
        self.assertIsNone(decisions["24"]["code"])
        self.assertEqual(decisions["30"]["code"], "company1")
        self.rows[0]["relative"] = 1
        with self.assertRaises(ValueError):
            replay_votes(frames, answers)

    def test_demo_does_not_start_gpu(self) -> None:
        with patch.object(strategy, "predictor") as loader:
            r = strategy.example()
            self.assertEqual(r["stats"]["agent"]["sessions"], 12)
            self.assertGreater(r["stats"]["agent"]["count"], 0)
            loader.assert_not_called()


class PipelineTests(unittest.TestCase):
    def test_fresh_run_and_replay(self) -> None:
        with tempfile.TemporaryDirectory(dir=ROOT) as work:
            folder = Path(work)
            data = folder / "data"
            data.mkdir()
            panel = strategy.synthetic()
            np.savez(data / "sample.npz", **vars(panel))

            def new_run(run):
                dest = folder / "artifacts/runs" / run
                dest.mkdir(parents=True)
                return dest

            with (
                patch.object(strategy, "ROOT", folder),
                patch.object(strategy, "new_run", new_run),
                patch.object(strategy, "validate") as checks,
                patch.object(strategy, "predictor", return_value=nullcontext(lambda q, menu: "W")),
            ):
                strategy.train("run1", "sample", panel.days[31], panel.days[33])
                strategy.infer("run1")
                checks.assert_called_once()
                stats = strategy.backtest("run1")
                self.assertEqual(stats["stats"]["agent"]["sessions"], 3)
                self.assertEqual(stats["stats"]["agent"]["count"], 0)
                self.assertEqual(strategy.backtest("run1"), stats)
                with self.assertRaises(ValueError):
                    strategy.infer("run1")
                (folder / "artifacts/runs/run1/answers.json").write_text("{}")
                with self.assertRaises(ValueError):
                    strategy.backtest("run1")


class BindingTests(unittest.TestCase):
    def test_default_pinned(self) -> None:
        with patch.object(runtime, "ROOT", BOUND):
            self.assertEqual(gpu_profile(), "NVIDIA TITAN RTX")

    def test_checkout_binding(self) -> None:
        model = "NVIDIA GeForce RTX 4090"
        with (
            patch.object(runtime, "BOUND", ROOT / "elsewhere"),
            patch("alphacue.runtime.owned") as local,
            patch("alphacue.runtime.tomllib.load") as config,
        ):
            local.return_value.is_file.return_value = True
            config.return_value = {"root": str(ROOT), "gpu": model}
            self.assertEqual(gpu_profile(), model)
            check_gpu(model + ", 19000, 10", model)
            for report in (
                "NVIDIA TITAN RTX, 21000, 0",
                model + ", 12000, 0",
                model + ", 19000, 77",
            ):
                with self.assertRaises(ValueError):
                    check_gpu(report, model)
            for invalid in (
                {"root": str(ROOT.parent), "gpu": model},
                {"root": str(ROOT), "gpu": "*"},
                {},
            ):
                config.return_value = invalid
                with self.assertRaises(ValueError):
                    gpu_profile()
            local.return_value.is_file.return_value = False
            with self.assertRaises(ValueError):
                gpu_profile()

    def test_infer_refuses_invalid_host_before_launch(self) -> None:
        with (
            patch.object(strategy, "load_run", return_value=(ROOT, {}, {})),
            patch("alphacue.runtime.sys.prefix", str(ROOT / "wrong")),
            patch.object(strategy, "predictor") as model,
            patch("alphacue.device.subprocess.check_output") as probe,
        ):
            with self.assertRaises(ValueError):
                strategy.infer("test")
            model.assert_not_called()
            probe.assert_not_called()
            self.assertNotIn("torch", sys.modules)
