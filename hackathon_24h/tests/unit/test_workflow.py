"""Fresh checkout tests. Only newly allocated sandbox files are written."""

import csv
import json
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

from alphacue import runtime, training, workflow
from alphacue.agent import Session
from alphacue.datasets import prepare
from alphacue.evidence import Document
from alphacue.market import synthetic
from alphacue.runtime import owned


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=runtime.ROOT)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.bars = self.data / "test.npz"
        self.docs = self.data / "docs.csv"
        self.labels = self.data / "labels.csv"
        for module in (workflow, training):
            ctx = patch.object(module, "ROOT", self.root)
            ctx.start()
            self.addCleanup(ctx.stop)

        def fresh(run):
            out = owned(self.root / "artifacts/runs" / runtime.name(run))
            out.mkdir(parents=True, exist_ok=False)
            return out

        for module in ("alphacue.workflow", "alphacue.datasets"):
            ctx = patch(module + ".new_run", fresh)
            ctx.start()
            self.addCleanup(ctx.stop)
        p = synthetic()
        days = [(date(2027, 1, 1) + timedelta(days=i)).strftime("%Y%m%d") for i in range(43)]
        self.start = days[32]
        with self.bars.open("xb") as f:
            b = np.concatenate([p.bars, p.bars[:21]])
            b[..., 4] *= 4
            np.savez(f, days=days, codes=p.codes, sectors=p.sectors, bars=b)
        items = [
            dict(
                code="S01",
                doc_id="A",
                published=days[31],
                received=days[31],
                kind="news",
                text="S01 제품 공개",
                family="event1",
            )
        ]
        with self.docs.open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(Document.__annotations__))
            w.writeheader()
            w.writerows(items)
        with self.labels.open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[*Document.__annotations__, "target"])
            w.writeheader()
            w.writerow(dict(items[0], target="제품·기술 공개 또는 검증"))
            w.writerow(
                dict(
                    items[0],
                    doc_id="B",
                    family="event2",
                    received=days[32],
                    text="성과",
                    target="계약 또는 판매 실적",
                )
            )

    def test_fresh_split_and_tamper_detection(self):
        prepare(self.labels, self.start, "reader")
        root, tr, te = training.verified_split("reader")
        self.assertEqual((len(tr), len(te)), (1, 1))
        with self.assertRaises(FileExistsError):
            prepare(self.labels, self.start, "reader")
        (root / "test.json").write_text("[]")
        with self.assertRaises(ValueError):
            training.verified_split("reader")

    def test_end_to_end_and_ledger(self):
        prepare(self.labels, self.start, "reader")
        workflow.import_snapshot("bars", self.bars, self.docs)
        workflow.classify("run", "bars", "reader", lambda p, c: "B")
        result = workflow.compare("run", self.start, lambda p, c: "W")
        self.assertEqual(result["agent"]["count"], 0)
        self.assertEqual(result["agent"]["sessions"], 11)
        self.assertEqual(len(result["difference_9d_pp"]), 3)
        self.assertGreater(result["quant"]["count"], 0)
        ledger = json.loads((self.root / "artifacts/runs/run/evaluation.json").read_bytes())[
            "ledger"
        ]
        self.assertTrue(all(x["model_last"] < x["day"] for x in ledger))
        with self.assertRaises(ValueError):
            workflow.compare("run", self.start, lambda p, c: "W")
        self.assertNotIn("torch", sys.modules)

    def test_reject_mutated_snapshot(self):
        workflow.import_snapshot("bars", self.bars, self.docs)
        (self.data / "bars/docs.csv").write_bytes(b"")
        with self.assertRaises(ValueError):
            workflow.dataset("bars")

    def test_bad_model_and_future_doc(self):
        p = synthetic()
        with self.assertRaises(ValueError):
            Session(p, 21, {}, lambda p, c: "A", lambda p, c: "A", model={"last": 20})
        future = Document("S01", "d", p.days[-1], p.days[-1], "news", "news", "event")
        with self.assertRaises(ValueError):
            Session(p, 21, {"S01": future}, lambda p, c: "A", lambda p, c: "A", screen=False)
