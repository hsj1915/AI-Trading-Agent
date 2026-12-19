"""Paper-only KRX limit orders. Uncertain submissions require reconciliation, never retries."""

import json
import math
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.request import Request, build_opener

from .agent import Intent
from .collect import NoRedirect
from .risk import Limits
from .runtime import ROOT, day, name, owned, require

URL = "https://mockapi.kiwoom.com/api/dostk/ordr"


class Transport(Protocol):
    def __call__(self, api_id: str, body: dict) -> dict: ...


class KiwoomPaper:
    """No configurable host, no redirect, no request or response body logging."""

    def __init__(self, token: str) -> None:
        require(token and not any(c.isspace() for c in token), "Missing mock token")
        self._token = token
        self._last = 0.0

    def __call__(self, api_id: str, body: dict) -> dict:
        require(
            api_id in ("kt10000", "kt10001")
            and body["dmst_stex_tp"] == "KRX"
            and body["trde_tp"] == "0",
            "Invalid paper order",
        )
        time.sleep(max(0.0, 0.21 - (time.monotonic() - self._last)))
        self._last = time.monotonic()
        request = Request(
            URL,
            data=json.dumps(body).encode(),
            headers={
                "authorization": "Bearer " + self._token,
                "api-id": api_id,
                "Content-Type": "application/json;charset=UTF-8",
            },
        )
        with build_opener(NoRedirect).open(request, timeout=5) as response:
            return json.loads(response.read(65536))


@dataclass(frozen=True)
class Quote:
    day: str
    code: str
    price: int
    reference: int
    previous_volume: int
    nav: float
    cash: float
    opening: float
    peak: float
    held: int
    age_seconds: float
    tradable: bool = True


class OrderBook:
    """Single-account durable outbox. Filled quantity is cumulative per broker order."""

    def __init__(self, book: str, send: Transport, limits: Limits) -> None:
        folder = owned(ROOT / "local/paper")
        folder.mkdir(exist_ok=True, parents=True)
        path = owned(folder / (name(book) + ".sqlite"), folder)
        for suffix in ("-journal", "-wal", "-shm"):
            owned(Path(str(path) + suffix), folder)
        self.db = sqlite3.connect(path)
        self.send = send
        self.limits = limits
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, code TEXT, qty INTEGER, filled INTEGER, status TEXT, number TEXT)"
        )
        self.db.execute("CREATE TABLE IF NOT EXISTS limits(day TEXT PRIMARY KEY, stopped INTEGER)")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def manage(
        self, decision: Intent, quote: Quote, *, entry: int, elapsed: int, close: float
    ) -> str:
        """Prioritize exits on closed-bar evidence before considering the model."""
        require(
            quote.held > 0 and entry > 0 and elapsed >= 0 and math.isfinite(close) and close > 0,
            "Invalid position",
        )
        lim = self.limits
        if (
            quote.nav <= quote.peak * (1 - lim.emergency)
            or close <= entry * (1 - lim.stop)
            or elapsed >= 60
        ):
            decision = Intent("SELL", quote.code, "risk")
        require(decision.action in {"HOLD", "SELL"}, "Already holding")
        return self.submit(decision, quote)

    def submit(self, decision: Intent, quote: Quote) -> str:
        q = quote
        day(q.day)
        require(
            (decision.action not in {"SELL", "BUY"} or q.code == decision.code)
            and re.fullmatch("[0-9]{6}", q.code),
            "Unmatched stock",
        )
        require(
            type(q.price) is int
            and q.price > 0
            and type(q.held) is int
            and q.held >= 0
            and q.tradable
            and 0 <= q.age_seconds < 5,
            "Invalid quote",
        )
        buy = decision.action == "BUY"
        lim = self.limits
        require(
            all(math.isfinite(x) and x > 0 for x in (q.opening, q.nav, q.peak))
            and q.peak >= max(q.nav, q.opening),
            "Invalid NAV",
        )
        freeze = q.nav <= q.peak * (1 - lim.freeze)
        stop = q.nav <= q.opening * (1 - lim.daily_loss)
        with self.db:
            if freeze or stop:
                self.db.execute(
                    "INSERT OR REPLACE INTO limits VALUES (?,1)", ("ALL" if freeze else q.day,)
                )
        if decision.action not in {"BUY", "SELL"}:
            return "SKIPPED"
        qty = q.held
        if buy:
            if (
                q.held
                or not math.isfinite(q.reference)
                or q.reference <= 0
                or q.price > q.reference * (1 + lim.gap)
                or not math.isfinite(q.cash)
            ):
                return "BLOCKED"
            qty = min(
                lim.size(q.nav, q.price, q.previous_volume),
                math.floor(q.cash / (q.price * (1 + lim.buy_fee))),
            )
        if qty <= 0:
            return "BLOCKED"
        key = q.day + "-" + decision.action
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if (
                buy
                and self.db.execute(
                    "SELECT 1 FROM limits WHERE day IN (?, 'ALL')", (q.day,)
                ).fetchone()
            ):
                return "BLOCKED"
            if not buy:
                prior = self.db.execute(
                    "SELECT COUNT(*) FROM orders WHERE id LIKE ?", (key + "%",)
                ).fetchone()[0]
                if prior:
                    last = self.db.execute(
                        "SELECT code,status,qty-filled FROM orders WHERE id LIKE ? ORDER BY rowid DESC LIMIT 1",
                        (key + "%",),
                    ).fetchone()
                    if (
                        last[0] != q.code
                        or last[1] not in ("CANCELLED", "REJECTED")
                        or qty > last[2]
                    ):
                        return "BLOCKED"
                    key += "-" + str(prior + 1)
            if self.db.execute(
                "SELECT 1 FROM orders WHERE id=? OR status IN ('UNKNOWN','OPEN','PARTIAL')", (key,)
            ).fetchone():
                return "BLOCKED"
            self.db.execute("INSERT INTO orders VALUES (?,?,?,0,'UNKNOWN','')", (key, q.code, qty))
        body = dict(
            dmst_stex_tp="KRX", stk_cd=q.code, ord_qty=str(qty), ord_uv=str(q.price), trde_tp="0"
        )
        try:
            res = self.send("kt10000" if buy else "kt10001", body)
        except (OSError, ValueError, TimeoutError):
            return "UNKNOWN"
        if not isinstance(res, dict) or type(res.get("return_code")) is not int:
            return "UNKNOWN"
        if res["return_code"] != 0:
            self.reconcile(key, "REJECTED", 0, "")
            return "REJECTED"
        number = res.get("ord_no")
        if not isinstance(number, str) or not number.isdigit():
            return "UNKNOWN"
        self.reconcile(key, "OPEN", 0, number)
        return "OPEN"

    def reconcile(self, key: str, status: str, filled: int, number: str) -> None:
        """Feed verified broker status. Unknown requests block further submissions after restart."""
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT qty,filled,status,number FROM orders WHERE id=?", (key,)
            ).fetchone()
            require(row and row[2] in ("UNKNOWN", "OPEN", "PARTIAL"), "Not an open order")
            require(
                type(filled) is int
                and row[1] <= filled <= row[0]
                and (not row[3] or row[3] == number),
                "Invalid fill",
            )
            require(
                status in ("OPEN", "PARTIAL", "FILLED", "CANCELLED", "REJECTED"), "Unknown status"
            )
            require(
                number.isdigit() or (status == "REJECTED" and filled == 0), "Missing broker number"
            )
            require(
                (status == "FILLED") == (filled == row[0])
                and (status not in ("OPEN", "REJECTED") or filled == 0)
                and (status != "PARTIAL" or filled > 0),
                "Inconsistent status",
            )
            self.db.execute(
                "UPDATE orders SET status=?,filled=?,number=? WHERE id=?",
                (status, filled, number, key),
            )
