"""No contact with a brokerage or device. Every transport is a local test double."""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from alphacue.agent import Intent
from alphacue.audit import recorded
from alphacue.device import LOCK, MODELS, SMI, check_gpu, manifest, validate
from alphacue.market import synthetic
from alphacue.metrics import paired, summary
from alphacue.paper import URL, KiwoomPaper, OrderBook, Quote
from alphacue.replay import Account
from alphacue.risk import Equity, Limits
from alphacue.runtime import ROOT, name, owned, verify_host
from alphacue.workflow import demo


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
        self.account.session(
            self.p, 0, lambda s: Intent("BUY", "S00") if s == 30 else Intent("WAIT")
        )
        (t,) = self.account.trades
        self.assertEqual((t["slot"], t["pending"], t["exit_slot"]), (31, "stop", 32))

    def test_missing_liquidity_defers_exit(self):
        self.p.bars[0, 0, 37, 4] = 0
        self.account.session(
            self.p, 0, lambda s, *args: Intent("BUY", "S00") if not args else Intent("HOLD")
        )
        self.assertEqual(self.account.trades[0]["exit_slot"], 38)

    def test_price_gap(self):
        self.p.bars[0, 0, 25, :4] = 10201
        self.account.session(self.p, 0, lambda s: Intent("BUY", "S00"))
        self.assertEqual(len(self.account.rejects), 1)
        self.assertFalse(self.account.trades)

    def test_overflow_carry(self):
        self.p.bars[0, 0, 37:, 4] = 0
        self.account.session(self.p, 0, lambda s, *args: Intent("BUY", "S00"))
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
            self.account.session(self.p, i, lambda s: Intent("WAIT"))
        result = self.account.result()
        self.assertIsNone(summary(result)["m9"])
        self.assertIsNone(paired(result, result))
        self.assertFalse(result["trades"])

    def test_no_malformed_alias(self):
        self.assertEqual(
            recorded("d", {"d/24/0": "A"}, {"d/24/0": {"choices": "AW", "options": {}}})(24).action,
            "WAIT",
        )

    def test_demo(self):
        out = demo()
        self.assertEqual(
            [(d["slot"], d["action"]) for d in out["decisions"]],
            [(24, "WAIT"), (30, "BUY"), (36, "SELL")],
        )
        self.assertEqual(out["fills"], 2)


class PaperTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(root.cleanup)
        p = patch("alphacue.paper.ROOT", Path(root.name))
        p.start()
        self.addCleanup(p.stop)
        self.transport = Mock(return_value={"return_code": 0, "ord_no": "0000001"})
        self.q = Quote(
            "20260105", "000001", 10000, 10000, 100000, 10000000, 10000000, 10000000, 10000000, 0, 1
        )
        self.buy = Intent("BUY", self.q.code)
        self.book = self.newbook()

    def newbook(self):
        book = OrderBook("test", self.transport, Limits.load())
        self.addCleanup(book.close)
        return book

    def test_restart_and_partial_fill(self):
        self.assertEqual(self.book.submit(self.buy, self.q), "OPEN")
        self.book.reconcile("20260105-BUY", "PARTIAL", 5, "0000001")
        second = self.newbook()
        self.assertEqual(second.submit(self.buy, self.q), "BLOCKED")
        with self.assertRaises(ValueError):
            second.reconcile("20260105-BUY", "FILLED", 4, "0000001")
        second.reconcile("20260105-BUY", "FILLED", 151, "0000001")
        self.assertEqual(second.submit(self.buy, self.q), "BLOCKED")
        self.assertEqual(self.transport.call_count, 1)
        self.assertEqual(self.transport.call_args.args[0], "kt10000")
        self.assertEqual(second.submit(Intent("SELL", "000001"), replace(self.q, held=151)), "OPEN")
        self.assertEqual(self.transport.call_args.args[0], "kt10001")

    def test_timeout_no_blind_retry(self):
        self.transport.side_effect = TimeoutError
        self.assertEqual(self.book.submit(self.buy, self.q), "UNKNOWN")
        self.assertEqual(self.newbook().submit(self.buy, self.q), "BLOCKED")
        self.transport.assert_called_once()

    def test_stale_and_gap(self):
        with self.assertRaises(ValueError):
            self.book.submit(self.buy, replace(self.q, age_seconds=6))
        self.assertEqual(self.book.submit(self.buy, replace(self.q, price=10201)), "BLOCKED")
        self.transport.assert_not_called()

    def test_halt_survives_restart(self):
        self.assertEqual(self.book.submit(self.buy, replace(self.q, nav=9200000)), "BLOCKED")
        self.assertEqual(
            self.newbook().submit(self.buy, replace(self.q, day="20260106")), "BLOCKED"
        )

    def test_stop_overrides_hold_and_retry_needs_reconciliation(self):
        q = replace(self.q, held=10)

        def exit_now():
            return self.book.manage(Intent("HOLD", q.code), q, entry=10000, elapsed=5, close=9600)

        self.assertEqual(exit_now(), "OPEN")
        self.assertEqual(exit_now(), "BLOCKED")
        self.book.reconcile("20260105-SELL", "CANCELLED", 0, "0000001")
        self.assertEqual(exit_now(), "OPEN")
        self.assertEqual(self.transport.call_count, 2)
        self.assertEqual(self.transport.call_args.args[0], "kt10001")

    def test_stale_balance_after_confirmed_sale(self):
        held = replace(self.q, held=10)
        sale = Intent("SELL", held.code)
        self.assertEqual(self.book.submit(sale, held), "OPEN")
        self.book.reconcile("20260105-SELL", "FILLED", 10, "0000001")
        self.assertEqual(self.newbook().submit(sale, held), "BLOCKED")
        self.transport.assert_called_once()

    def test_daily_loss_seen_while_waiting(self):
        self.book.submit(Intent("WAIT"), replace(self.q, nav=9700000))
        self.assertEqual(self.book.submit(self.buy, self.q), "BLOCKED")

    def test_mock_only(self):
        self.assertEqual(URL, "https://mockapi.kiwoom.com/api/dostk/ordr")
        with self.assertRaises(ValueError):
            KiwoomPaper("")
        self.assertEqual(self.book.submit(Intent("WAIT"), self.q), "SKIPPED")
        self.transport.assert_not_called()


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
            for key in ("D03", "D04"):
                self.assertIn("model.safetensors", manifest(key)["assets"])
                for b, lock_path, s in (
                    (MODELS / "wrong", LOCK, SMI),
                    (MODELS / (key + "_base"), ROOT / "bad", SMI),
                    (MODELS / (key + "_base"), LOCK, ROOT / "smi"),
                ):
                    with self.assertRaises(ValueError):
                        validate(key, b, lock_path, s)
            launch.assert_not_called()
        self.assertNotIn("torch", sys.modules)
