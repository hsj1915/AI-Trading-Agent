"""Read-only D06 regression. No inference, model loading, or modification of frozen runs."""

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

from .agent import Intent
from .market import Panel
from .metrics import summary
from .replay import Account, Policy
from .risk import Limits
from .runtime import ROOT, digest, owned, require


def frozen_panel(days: tuple[str, ...], codes: tuple[str, ...]) -> Panel:
    folder = ROOT / "data/minutes_A06"
    manifest = json.loads(owned(folder / "manifest.json").read_bytes())
    bars = np.zeros((len(days), len(codes), 72, 5))
    for record in manifest["files"]:
        code = record["symbol"][:6]
        if code not in codes or record["interval"] != "5m" or "error" in record:
            continue
        p = owned(folder / record["file"], folder)
        require(digest(p) == record["hash"], "Minute archive hash mismatch")
        src = json.loads(p.read_bytes())["chart"]["result"][0]
        require(
            src["meta"]["symbol"] == record["symbol"] and src["meta"]["dataGranularity"] == "5m",
            "Wrong series",
        )
        q = src["indicators"]["quote"][0]
        for epoch, *row in zip(
            src["timestamp"],
            *(q[k] for k in ("open", "high", "low", "close", "volume")),
            strict=True,
        ):
            dt = datetime.fromtimestamp(epoch, timezone(timedelta(hours=9)))
            d = dt.strftime("%Y%m%d")
            m = (dt.hour - 9) * 60 + dt.minute
            if d not in days or m % 5 or dt.second or not 0 <= m < 360 or None in row:
                continue
            o, h, low, c, v = row
            if np.isfinite(row).all() and 0 < low <= min(o, c) <= max(o, c) <= h and v >= 0:
                bars[days.index(d), codes.index(code), m // 5] = row
    return Panel(bars, days, codes, ("legacy",) * len(codes))


def recorded(d: str, answers: dict, inputs: dict) -> Policy:
    def choose(t: int, held: str | None = None, entry: float | None = None) -> Intent:
        key = f"{d}/{t - 6}/{held}" if held is not None else f"{d}/{t}/0"
        x = inputs.get(key, {})
        a = answers.get(key)
        if a not in tuple(x.get("choices", "")):
            return Intent("HOLD" if held else "WAIT", reason="invalid")
        if held:
            return Intent("SELL" if a == "S" else "HOLD", held)
        if a == "W" or a not in x["options"]:
            return Intent("WAIT")
        return Intent("BUY", x["options"][a])

    return choose


def audit() -> dict:
    root = ROOT / "artifacts/experiments"

    def read(p: str) -> Any:
        return json.loads(owned(root / p, root).read_bytes())

    expected = read("D06/accounts.json")
    inputs = read("D03/inputs.json")
    answers = {row["id"]: row["answer"] for row in read("D06/decisions.json")}
    days = tuple(r["day"] for r in expected["days"])
    codes = tuple(sorted({c for x in inputs.values() for c in x.get("options", {}).values()}))
    panel = frozen_panel(days, codes)
    account = Account(Limits.load())
    for i, d in enumerate(days):
        account.session(panel, i, recorded(d, answers, inputs), legacy=True)
    actual = account.result()
    for key in ("net", "mdd", "open", "days"):
        require(actual[key] == expected[key], f"D06 {key} differs")
    require(len(actual["rejects"]) == len(expected["rejects"]), "Different rejection count")
    for trade, old in zip(actual["trades"], expected["trades"], strict=True):
        for k in (
            "code",
            "day",
            "slot",
            "entry",
            "qty",
            "cost",
            "pending",
            "exit_day",
            "exit_slot",
            "exit_price",
            "pnl",
        ):
            require(trade[k] == old[k], f"D06 trade field {k} differs")
    return summary(actual)
