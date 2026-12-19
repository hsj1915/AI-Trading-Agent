import unittest
from dataclasses import replace

import numpy as np

from alphacue.market import Panel
from alphacue.net_return import Sample, fit, outcome, predict
from alphacue.risk import Limits


class ReturnTargets(unittest.TestCase):
    def setUp(self) -> None:
        bars = np.full((1, 1, 72, 5), 100.0)
        bars[..., 4] = 10000
        self.p = Panel(bars, ("20260102",), ("test",), ("sector",))
        self.limits = Limits.load()
        self.data = [Sample(i // 20, 24, "x", (0.0,), -30.0) for i in range(200)]

    def test_cost_and_execution_slots(self) -> None:
        self.p.bars[0, 0, 24, :4] = 120
        self.p.bars[0, 0, 31, :4] = 101
        actual = outcome(self.p, 0, 24, "test", self.limits)
        self.assertAlmostEqual(actual, (101 * 0.9975 / 100.05 - 1) * 1e4)

    def test_stop_at_next_open(self) -> None:
        self.p.bars[0, 0, 26, :4] = 96
        self.p.bars[0, 0, 27, :4] = 94
        actual = outcome(self.p, 0, 24, "test", self.limits)
        self.assertAlmostEqual(actual, (94 * 0.9975 / 100.05 - 1) * 1e4)

    def test_rejected_entry_and_unavailable_exit(self) -> None:
        self.p.bars[0, 0, 25, :4] = 103
        self.assertIsNone(outcome(self.p, 0, 24, "test", self.limits))
        self.p.bars[0, 0, 25, :4] = 100
        self.p.bars[0, 0, 31, :] = 0
        self.assertIsNone(outcome(self.p, 0, 24, "test", self.limits))

    def test_embargo_and_forecast(self) -> None:
        future = replace(self.data[0], day=10, net=9000)
        model = fit(self.data, 11)
        self.assertEqual(model, fit([*self.data, future], 11))
        scores = predict(model, {"predictors": (0.0,)}, 11)
        self.assertAlmostEqual(scores["net"], -30)
        self.assertAlmostEqual(scores["loss"], 30)
        self.assertAlmostEqual(scores["score"], -37.5)
        with self.assertRaises(ValueError):
            predict(model, {"predictors": (0.0,)}, 10)

    def test_downside_is_unconditional_loss_component(self) -> None:
        rows = [replace(r, net=30) if i % 2 else r for i, r in enumerate(self.data)]
        scores = predict(fit(rows, 11), {"predictors": (0.0,)}, 11)
        self.assertAlmostEqual(scores["net"], 0)
        self.assertAlmostEqual(scores["loss"], 15)

    def test_short_history_is_invalid(self) -> None:
        with self.assertRaises(ValueError):
            fit(self.data, 10)
