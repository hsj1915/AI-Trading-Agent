"""Chronological, event-family-disjoint samples use the inference taxonomy."""

import csv
from pathlib import Path

from .evidence import TAXONOMY, Document
from .runtime import day, digest, new_run, owned, require, save


def split(rows: list[dict], cutoff: str) -> tuple[list[dict], list[dict]]:
    day(cutoff)
    train: list[dict] = []
    test: list[dict] = []
    seen: set[str] = set()
    texts: set[str] = set()
    families: dict[tuple[str, str], bool] = {}
    for row in rows:
        doc = Document(**{k: row[k].strip() for k in Document.__annotations__})
        raw = row["target"].strip()
        prompt, choices = doc.prompt()
        label = TAXONOMY[doc.kind].index(raw)
        before = doc.received < cutoff
        require(
            doc.doc_id not in seen and doc.fingerprint not in texts and prompt not in texts,
            "Duplicate ID, text or excerpt",
        )
        require(
            families.setdefault((doc.code, doc.family), before) == before,
            "Event family crosses split",
        )
        seen.add(doc.doc_id)
        texts.update([doc.fingerprint, prompt])
        (train if before else test).append(
            dict(
                key=doc.doc_id,
                date=doc.received,
                task=doc.kind,
                prompt=prompt,
                choices=choices,
                target=choices[label],
            )
        )
    require(train and test, "Need data on both sides of cutoff")
    return train, test


def prepare(source: Path, cutoff: str, run: str) -> dict:
    with owned(source).open(encoding="utf-8-sig", newline="") as f:
        train, test = split(list(csv.DictReader(f)), cutoff)
    folder = new_run(run)
    save(folder / "train.json", train)
    save(folder / "test.json", test)
    out = dict(
        cutoff=cutoff,
        train=len(train),
        test=len(test),
        source=digest(source),
        hashes={n: digest(folder / n) for n in ("train.json", "test.json")},
    )
    save(folder / "manifest.json", out)
    return out
