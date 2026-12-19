"""Public synthetic demo and two-process offline research workflow."""

import json
import shutil
from pathlib import Path

from .agent import Intent, Predict, Session, fingerprint
from .evidence import Document, read, visible
from .market import Panel, candidates, features, synthetic
from .metrics import paired, summary
from .replay import Account
from .risk import Limits
from .runtime import ROOT, digest, name, new_run, owned, require, save
from .timeseries import train


def dataset(run: str) -> tuple[Panel, list[Document], str]:
    base = owned(ROOT / "data" / name(run))
    manifest = owned(base / "manifest.json")
    data = json.loads(manifest.read_bytes())
    for file in ("bars.npz", "docs.csv"):
        require(digest(base / file) == data["files"][file], "Dataset changed")
    return Panel.load(base / "bars.npz"), read(base / "docs.csv"), digest(manifest)


def import_snapshot(run: str, bars: Path, documents: Path) -> dict:
    """Import an independently timestamped archive, never backdate freshly fetched news."""
    panel = Panel.load(bars)
    docs = read(documents)
    require(
        all(d.code in panel.codes for d in docs) and len({d.doc_id for d in docs}) == len(docs),
        "Unmatched or duplicate document",
    )
    dest = owned(ROOT / "data" / name(run))
    dest.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for file, src in (("bars.npz", bars), ("docs.csv", documents)):
        hashes[file] = digest(src)
        with owned(src).open("rb") as source, owned(dest / file).open("xb") as out:
            shutil.copyfileobj(source, out)
        require(digest(dest / file) == hashes[file], "Changed during import")
    save(dest / "manifest.json", dict(origin="provided_archive", files=hashes))
    return dict(stocks=len(panel.codes), days=len(panel.days), documents=len(docs))


def demo() -> dict:
    """A deterministic double exercises both LLM boundaries without weights or credentials."""
    panel = synthetic()
    i = len(panel.days) - 1
    code = candidates(features(panel, i, 24, screen=False), [])[0]
    doc = Document(
        code,
        "item",
        panel.days[i - 1],
        panel.days[i - 1],
        "sales",
        "매출액 | 당해실적 | 120 | 90 |",
        "event",
    )
    calls = 0

    def judge(prompt: str, choices: str) -> str:
        nonlocal calls
        if choices == "SH":
            return "S"
        calls += 1
        if calls <= 3:
            return "W"
        payload = json.loads(prompt.split("\n")[-1])
        return next((k for k, v in payload.items() if v["verified"] == "매출 증가"), "W")

    agent = Session(panel, i, visible([doc], panel.days, i), lambda p, c: "B", judge, screen=False)
    account = Account(Limits.load())
    account.session(panel, i, agent)
    require(
        len(account.trades) == 1 and account.trades[0]["pending"] == "llm", "Demo did not complete"
    )
    return dict(
        mode="synthetic, simulated choices",
        samples=agent.model["n"],
        documents=len(agent.evidence),
        decisions=agent.log,
        fills=len(account.trades) * 2,
    )


def classify(run: str, source: str, adapter: str, reader: Predict) -> dict:
    panel, docs, stamp = dataset(source)
    require(all(d.code in panel.codes for d in docs), "Unknown company")
    folder = new_run(run)
    answers = {}
    for d in docs:
        prompt, choices = d.prompt()
        key = fingerprint(adapter, prompt, choices, [])
        if key not in answers:
            ans = reader(prompt, choices)
            require(ans in tuple(choices), "Malformed answer")
            answers[key] = ans
    save(
        folder / "labels.json", dict(dataset=stamp, source=source, adapter=adapter, answers=answers)
    )
    save(folder / "receipt.json", dict(labels=digest(folder / "labels.json")))
    return dict(documents=len(docs), unique_inputs=len(answers))


def compare(run: str, start: str, judge: Predict) -> dict:
    folder = owned(ROOT / "artifacts/runs" / name(run))
    receipt = json.loads(owned(folder / "receipt.json").read_bytes())
    require(receipt["labels"] == digest(folder / "labels.json"), "Reader outputs modified")
    data = json.loads(owned(folder / "labels.json").read_bytes())
    p, docs, stamp = dataset(data["source"])
    require(stamp == data["dataset"] and start in p.days, "Snapshot or start date mismatch")
    if data["adapter"] == "original":
        require(start > "20261029", "Before original training cutoff")
    else:
        meta = owned(ROOT / "artifacts/runs" / name(data["adapter"]) / "manifest.json")
        require(json.loads(meta.read_bytes())["cutoff"] <= start, "Reader training enters replay")

    def reader(prompt: str, choices: str) -> str:
        key = fingerprint(data["adapter"], prompt, choices, [])
        require(key in data["answers"], "Missing document response")
        return data["answers"][key]

    require(not (folder / "comparison.json").exists(), "Results are immutable")
    agent_book, baseline = Account(Limits.load()), Account(Limits.load())
    ledger = []
    for i in range(p.days.index(start), len(p.days)):
        model = train(p, i)
        active = visible(docs, p.days, i)
        session = Session(p, i, active, reader, judge, model=model)
        picks = candidates(features(p, i, 24), list(active))

        def quant(
            t: int, held: str | None = None, entry: float | None = None, pool: list[str] = picks
        ) -> Intent:
            if held:
                return Intent("HOLD", held)
            return Intent("BUY", pool[0]) if pool else Intent("WAIT")

        agent_book.session(p, i, session)
        baseline.session(p, i, quant)
        ledger.append(
            dict(day=p.days[i], model_last=p.days[model["last"]], slate=picks, actions=session.log)
        )
    a, b = agent_book.result(), baseline.result()
    result = dict(
        agent=summary(a),
        quant=summary(b),
        difference_9d_pp=paired(a, b),
        start=start,
        dataset=stamp,
    )
    save(folder / "evaluation.json", dict(ledger=ledger, agent=a, quant=b))
    save(folder / "comparison.json", result)
    return result
