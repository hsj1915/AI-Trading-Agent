"""Explicit sources, time-stamped snapshots, no notebook or prior-run dependency."""

import csv
import hashlib
import html
import json
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

import numpy as np

from .evidence import Document
from .market import Panel
from .runtime import ROOT, day, digest, name, owned, require, save

KST = timezone(timedelta(hours=9))


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def fetch(url: str) -> bytes:
    """Refuse credentials, unapproved hosts and redirects even in supplied source lists."""
    p = urlsplit(url)
    require(
        p.scheme == "https"
        and p.netloc in {"kind.krx.co.kr", "news.samsung.com", "query1.finance.yahoo.com"}
        and not p.fragment,
        "Unapproved URL",
    )
    time.sleep(0.65)
    with build_opener(NoRedirect).open(
        Request(url, headers={"User-Agent": "AlphaCue Research/0.2"}), timeout=30
    ) as response:
        body = response.read(16_777_217)
        require(0 < len(body) <= 16_777_216, "Empty or oversized response")
        return body


def parse_bars(raw: bytes, symbol: str) -> dict[str, np.ndarray]:
    series = json.loads(raw)["chart"]["result"][0]
    info = series["meta"]
    require(
        info["symbol"] == symbol and info["currency"] == "KRW" and info["dataGranularity"] == "5m",
        "Unexpected market feed",
    )
    q = series["indicators"]["quote"][0]
    out: dict[str, np.ndarray] = {}
    seen = set()
    for epoch, *row in zip(
        series["timestamp"],
        *(q[k] for k in ("open", "high", "low", "close", "volume")),
        strict=True,
    ):
        now = datetime.fromtimestamp(epoch, KST)
        minutes = (now.hour - 9) * 60 + now.minute
        if not 0 <= minutes < 360 or minutes % 5 or now.second or None in row:
            continue
        require(epoch not in seen, "Duplicate timestamp")
        seen.add(epoch)
        out.setdefault(now.strftime("%Y%m%d"), np.zeros((72, 5)))[minutes // 5] = row
    require(out, "No completed series")
    return out


def extract(raw: bytes, kind: str) -> str:
    text = raw.decode("utf-8")

    def clean(s: str) -> str:
        return " ".join(html.unescape(re.sub("<[^>]+>", " ", s)).split())

    if kind == "news":
        block = text.split('class="single_contents">', 1)
        require(len(block) == 2, "Unexpected press page")
        return "\n".join(
            clean(x)
            for x in re.findall(r"<p\b[^>]*>(.*?)</p>", block[1].split("</div>")[0], re.S | re.I)
        )
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", text, re.S | re.I)
    return "\n".join(
        " | ".join(clean(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S | re.I))
        for r in rows
    )


def collect(run: str, universe: Path, documents: Path | None = None) -> dict:
    """Use a dated, independently supplied universe. An incomplete run has no seal."""
    target = owned(ROOT / "data" / name(run))
    target.mkdir(parents=True, exist_ok=False)
    sources = []

    def archive(uri: str) -> bytes:
        raw = fetch(uri)
        file = owned(target / (hashlib.sha256(uri.encode()).hexdigest() + ".raw"), target)
        with file.open("xb") as f:
            f.write(raw)
        sources.append(
            dict(
                uri=uri,
                retrieved=datetime.now(KST).isoformat(),
                sha256=digest(file),
                file=file.name,
            )
        )
        return raw

    with owned(universe).open(encoding="utf-8-sig", newline="") as f:
        stocks = list(csv.DictReader(f))
    require(stocks and len({x["symbol"][:6] for x in stocks}) == len(stocks), "Duplicate symbol")
    bars = []
    for row in stocks:
        sym = row["symbol"]
        require(re.fullmatch(r"[0-9]{6}\.(KS|KQ)", sym), "Invalid exchange symbol")
        b = parse_bars(
            archive(
                "https://query1.finance.yahoo.com/v8/finance/chart/"
                + sym
                + "?range=60d&interval=5m"
            ),
            sym,
        )
        bars.append(b)
    today = datetime.now(KST).strftime("%Y%m%d")
    dates = tuple(sorted({d for b in bars for d in b if d < today}))
    require(
        dates and all(day(x["asof"]) <= dates[0] for x in stocks),
        "Universe dated after observation start",
    )
    matrix = np.array([[b.get(d, np.zeros((72, 5))) for b in bars] for d in dates])
    panel = Panel(
        matrix, dates, tuple(x["symbol"][:6] for x in stocks), tuple(x["sector"] for x in stocks)
    )
    with owned(target / "bars.npz").open("xb") as stream:
        np.savez(stream, bars=matrix, days=dates, codes=panel.codes, sectors=panel.sectors)
    docs = []
    if documents:
        with owned(documents).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                uri = row["url"]
                kind = row["kind"]
                require(row["code"] in panel.codes and row["issuer"].strip(), "Unknown issuer")
                require(
                    uri.startswith(
                        "https://news.samsung.com/kr/"
                        if kind == "news"
                        else "https://kind.krx.co.kr/external/"
                    ),
                    "Unexpected document host",
                )
                text = extract(archive(uri), kind)
                require(row["issuer"] in text, "Unverified issuer")
                doc = Document(
                    row["code"],
                    row["doc_id"],
                    row["published"],
                    sources[-1]["retrieved"][:10].replace("-", ""),
                    kind,
                    text,
                    row["family"],
                )
                docs.append(vars(doc))
    with owned(target / "docs.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(Document.__annotations__))
        w.writeheader()
        w.writerows(docs)
    save(
        target / "manifest.json",
        dict(
            sources=sources,
            universe=digest(universe),
            files={n: digest(target / n) for n in ("bars.npz", "docs.csv")},
        ),
    )
    return dict(stocks=len(stocks), days=len(dates), documents=len(docs))
