"""Causal training, data integrity, time boundaries and decision safety."""

import json
import unittest
from dataclasses import asdict, replace
from unittest.mock import patch

import numpy as np

from alphacue.agent import Candidate, decide, fingerprint, interpret, prompt_for
from alphacue.collect import extract, fetch, parse_bars
from alphacue.datasets import split
from alphacue.evidence import Document, reconcile, visible
from alphacue.market import features, synthetic
from alphacue.timeseries import experiment, fit


def doc(code="A", text="매출액 | 당해실적 | 1,200 | 900 |", kind="sales"):
    return Document(code, "doc" + code, "20260101", "20260102", kind, text, "event" + code)


def item(code, info=None):
    return Candidate(code, 100, 50, [0.0] * 6, 0.6, info)


class MarketTests(unittest.TestCase):
    def test_no_future_features(self):
        p = synthetic()
        before = experiment(p, screen=False)
        self.assertEqual(before["model"]["n"], 240)
        self.assertEqual(before["model"]["last"], before["decision_day"] - 2)
        p.bars[-1, :, 24:, :4] *= 2
        p.bars[-2, :, 30:, :4] *= 3
        self.assertEqual(before, experiment(p, screen=False))

    def test_no_current_day_universe(self):
        p = synthetic()
        before = p.eligible(21)
        p.bars[-1, :, :, 4] = 10000000
        self.assertEqual(p.eligible(21), before)
        self.assertFalse(p.eligible(19))

    def test_bad_dates(self):
        p = synthetic()
        for d in ("20260230", "20301307", "2026011", p.days[-2]):
            with self.assertRaises(ValueError):
                replace(p, days=(*p.days[:-1], d))

    def test_bad_prices(self):
        for k, value in ((1, 1), (2, 1e9), (4, -1), (0, np.nan)):
            p = synthetic()
            p.bars[1, 2, 3, k] = value
            with self.assertRaises(ValueError):
                replace(p)

    def test_thin_market(self):
        p = synthetic()
        p.bars[-1, 1:, 23, 4] = 0
        self.assertFalse(features(p, 21, 24, screen=False))
        with self.assertRaises(ValueError):
            experiment(p, screen=False)

    def test_single_class(self):
        self.assertIsNone(fit([(i // 20, 24, "s", [0.1] * 6, 0) for i in range(200)], 12))

    def test_parse_duplicate_bar(self):
        result = dict(
            meta=dict(symbol="000001.KS", currency="KRW", dataGranularity="5m"),
            timestamp=[0, 0],
            indicators=dict(
                quote=[{k: [1, 1] for k in ("open", "high", "low", "close", "volume")}]
            ),
        )
        with self.assertRaises(ValueError):
            parse_bars(json.dumps({"chart": {"result": [result]}}).encode(), "000001.KS")

    def test_off_domain_source(self):
        with self.assertRaises(ValueError):
            fetch("https://invalid.invalid")

    def test_extract_without_research_document(self):
        self.assertEqual(extract(b"<tr><td>a</td><td>b</td></tr>", "sales"), "a | b")


class EvidenceTests(unittest.TestCase):
    def test_both_dates_must_have_passed(self):
        calendar = ("20260101", "20260102", "20260105", "20260106")
        self.assertFalse(visible([doc()], calendar, 1))
        self.assertIn("A", visible([doc()], calendar, 2))
        self.assertFalse(visible([doc()], calendar, 3))

    def test_sales(self):
        for a, b, label in (
            ("1,200", "1,199", "매출 증가"),
            ("100", "101", "매출 감소"),
            ("90", "90", "매출 동일"),
            ("-", "13", "불명확"),
        ):
            self.assertEqual(
                reconcile(doc(text=f"매출액 | 당해실적 | {a} | {b} |"), "매출 감소").label, label
            )

    def test_complex_change(self):
        for text, label in [
            ("정정사유 | 계약금액 및 공시 유보 기한 변경", "복합 정정"),
            ("정정사유 | 공시유보기한 연장", "공시 유보 기한 변경"),
            ("정정사유 | 계약기간 연장", "계약 기간 변경"),
            ("정정후\n계약금액 | 1,200 | 900", "계약금액 감소"),
            ("정정사유 | 계약금액 변경", "불명확"),
        ]:
            self.assertEqual(
                reconcile(doc(text=text, kind="contract"), "계약금액 증가").label, label
            )

    def test_identical_excerpts_never_mix(self):
        a, b = doc("A", "공시", "news"), doc("B", "공시", "news")
        evidence = [reconcile(a, "계약 또는 판매 실적"), reconcile(b, "행사·인사·기타")]
        prompt, _ = prompt_for([item("A", evidence[0]), item("B", evidence[1])])
        body = json.loads(prompt.splitlines()[-1])
        self.assertEqual([v["verified"] for v in body.values()], [x.label for x in evidence])
        with self.assertRaises(ValueError):
            prompt_for([item("A", evidence[1])])

    def test_disallow_unknown_reader_response(self):
        with self.assertRaises(ValueError):
            interpret({"A": doc()}, lambda p, c: "AB")

    def test_family_and_duplicate_split(self):
        a = dict(**asdict(doc()), target="매출 증가")
        b = dict(
            a,
            doc_id="next",
            text="매출액 | 당해실적 | 45 | 41 |",
            received="20260201",
            family="other",
        )
        tr, te = split([a, b], "20260201")
        self.assertEqual((len(tr), len(te)), (1, 1))
        for bad in (
            dict(b, family=a["family"]),
            dict(b, doc_id=a["doc_id"]),
            dict(b, text=a["text"] + " "),
            dict(b, target="A"),
        ):
            with self.assertRaises(ValueError):
                split([a, bad], "20260201")


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.items = [item(c) for c in "XYZ"]

    def test_position_bias_abstains(self):
        self.assertEqual(decide(self.items, lambda p, c: "A").action, "WAIT")

    def test_votes_map_to_security(self):
        it = iter(("B", "A", "C"))
        self.assertEqual(decide(self.items, lambda p, c: next(it)).code, "Y")

    def test_bad_response(self):
        for value in ("", None, "AA", "SELL", "Z"):
            self.assertEqual(decide(self.items, lambda *args, v=value: v).action, "WAIT")
        self.assertEqual(decide(self.items[:1], lambda p, c: "!", 100).action, "HOLD")

    def test_slow_answer(self):
        with patch("alphacue.agent.time.monotonic", side_effect=[0, 260]):
            self.assertEqual(decide(self.items, lambda p, c: "A").action, "WAIT")

    def test_cache_identity(self):
        hashes = {
            fingerprint(*args)
            for args in [
                ("a", "p", "AB", ["1", "2"]),
                ("b", "p", "AB", ["1", "2"]),
                ("a", "p", "AB", ["2", "1"]),
                ("a", "p", "BA", ["1", "2"]),
            ]
        }
        self.assertEqual(len(hashes), 4)
