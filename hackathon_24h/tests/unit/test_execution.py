"""Offline checks for fills, account limits and GPU ownership."""

import sys
import unittest
from dataclasses import replace
from unittest.mock import patch

from alphacue.device import LOCK, MODELS, SMI, check_gpu, manifest, validate
from alphacue.metrics import paired, summary
from alphacue.replay import Account
from alphacue.risk import Equity, Limits
from alphacue.runtime import ROOT, name, owned, verify_host
from alphacue.strategy import synthetic


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.p = synthetic()
        self.p.bars[:, :, :, :4] = 10000
        self.p.bars[:, :, :, 4] = 100000
        self.limits = Limits.load()
        self.account = Account(self.limits)

    def test_order_size(self):
        self.assertEqual(self.limits.size(10000000, 10000, 300), 3)
        self.assertEqual(self.limits.size(10000000, 10000, 100000), 151)
        self.assertEqual(self.limits.size(10000000, float("nan"), 10), 0)
        with self.assertRaises(ValueError):
            replace(self.limits, weight=1)

    def test_wait_then_stop(self):
        self.p.bars[0, 0, 31, 2:4] = 9600
        self.account.session(self.p, 0, lambda s: "S00" if s == 30 else None)
        (t,) = self.account.trades
        self.assertEqual((t["slot"], t["pending"], t["exit_slot"]), (31, "stop", 32))

    def test_missing_liquidity_defers_exit(self):
        self.p.bars[0, 0, 31, 4] = 0
        self.account.session(self.p, 0, lambda t: "S00")
        self.assertEqual(self.account.trades[0]["exit_slot"], 32)

    def test_price_gap(self):
        self.p.bars[0, 0, 25, :4] = 10201
        self.account.session(self.p, 0, lambda s: "S00")
        self.assertEqual(len(self.account.rejects), 1)
        self.assertFalse(self.account.trades)

    def test_overflow_carry(self):
        self.p.bars[0, 0, 31:, 4] = 0
        self.account.session(self.p, 0, lambda t: "S00")
        self.assertIsNotNone(self.account.pos)
        self.account.session(self.p, 1, lambda s: self.fail("No entry while carrying"))
        self.assertEqual(self.account.trades[0]["pending"], "carry")

    def test_mdd_and_daily_limits(self):
        equity = Equity(self.limits, 100, 100)
        equity.mark(98)
        equity.mark(101)
        self.assertTrue(equity.daily_block)
        equity.start(101)
        self.assertFalse(equity.daily_block)
        equity.mark(92)
        self.assertTrue(equity.frozen)
        equity.mark(90)
        self.assertEqual(equity.reason(100, 100), "emergency")

    def test_short_no_trade_window(self):
        for i in range(8):
            self.account.session(self.p, i, lambda s: None)
        result = self.account.result()
        self.assertIsNone(summary(result)["m9"])
        self.assertIsNone(paired(result, result))
        self.assertFalse(result["trades"])

    def test_fixed_exit(self):
        self.account.session(self.p, 0, lambda t: "S00")
        (trade,) = self.account.trades
        self.assertEqual((trade["slot"], trade["exit_slot"], trade["pending"]), (25, 31, "fixed30"))


class RuntimeTests(unittest.TestCase):
    def test_names(self):
        for candidate in ("../data", "CON", "a:b", "/abc", ""):
            with self.assertRaises(ValueError):
                name(candidate)
        with self.assertRaises(ValueError):
            owned(ROOT.parent / "outside")

    def test_device_limits(self):
        check_gpu("NVIDIA TITAN RTX, 15500, 70")
        for data in (
            "NVIDIA TITAN RTX, 15499, 0",
            "NVIDIA TITAN RTX, 20000, 71",
            "Other, 20000, 0",
        ):
            with self.assertRaises(ValueError):
                check_gpu(data)

    def test_host_ownership(self):
        with self.assertRaises(ValueError):
            verify_host(ROOT / "wrong.exe")
        with (
            patch("alphacue.device.verify_host"),
            patch("alphacue.device.subprocess.check_output") as launch,
        ):
            self.assertIn("model.safetensors", manifest("D04")["assets"])
            for b, lock_path, s in (
                (MODELS / "wrong", LOCK, SMI),
                (MODELS / "D04_base", ROOT / "bad", SMI),
                (MODELS / "D04_base", LOCK, ROOT / "smi"),
            ):
                with self.assertRaises(ValueError):
                    validate("D04", b, lock_path, s)
            launch.assert_not_called()
        self.assertNotIn("torch", sys.modules)
