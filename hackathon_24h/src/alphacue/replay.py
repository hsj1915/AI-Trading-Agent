"""Clock-driven cash account. No model sees an execution bar in advance."""

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Protocol

import numpy as np

from .agent import Intent
from .market import Panel
from .risk import Equity, Limits
from .runtime import require


class Policy(Protocol):
    def __call__(self, t: int, held: str | None = None, entry: float | None = None) -> Intent: ...


@dataclass
class Position:
    code: str
    day: str
    slot: int
    entry: float
    qty: int
    cost: float
    mark: float
    pending: str | None = None


class Account:
    """One entry per day. Daily and peak loss checks run at every available mark."""

    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self.cash = float(limits.initial)
        self.equity = Equity(limits, self.cash, self.cash)
        self.pos: Position | None = None
        self.days: list[dict] = []
        self.trades: list[dict] = []
        self.rejects: list[dict] = []

    def nav(self) -> float:
        return self.cash + (self.pos.mark * self.pos.qty if self.pos else 0)

    def mark(self, price: float) -> float:
        if self.pos:
            self.pos.mark = price
        value = self.nav()
        self.equity.mark(value)
        return value

    def enter(
        self,
        d: str,
        t: int,
        c: str,
        opening: float,
        volume: float,
        prev: np.ndarray,
        legacy: bool,
    ) -> None:
        lim = self.limits
        cap = prev[3] * (1 + lim.gap)
        # In production replay submit a fixed quantity and a price cap before the next bar.
        qty = lim.size(self.cash, opening if legacy else cap, prev[4])
        if not legacy:
            qty = min(qty, int(volume * lim.volume))
        if (
            not qty
            or not 0 < opening <= cap
            or volume <= 0
            or self.equity.frozen
            or self.equity.daily_block
        ):
            self.rejects.append(dict(day=d, slot=t, reason="price, liquidity or risk"))
            return
        cost = qty * opening * (1 + lim.buy_fee)
        require(cost <= self.cash, "Insufficient cash")
        self.cash -= cost
        self.pos = Position(c, d, t, opening, qty, cost, opening)

    def process(self, d: str, t: int, bar: np.ndarray, decision: Policy, exit_mode: str) -> float:
        pos = self.pos
        if pos is None:
            return 0.0
        o, h, low, c, v = map(float, bar)
        if pos.day != d:
            pos.pending = "carry"
        elapsed = t - pos.slot
        if not pos.pending:
            if elapsed >= 12:
                pos.pending = "deadline"
            elif elapsed >= 6 and exit_mode == "30":
                pos.pending = "fixed30"
            elif elapsed == 6 and exit_mode == "policy":
                # At t-1, i.e. 30 minutes from decision, after five completed holding bars.
                intent = decision(t - 1, pos.code, pos.entry)
                if intent.action == "SELL" and intent.code == pos.code:
                    pos.pending = "llm"
        if o <= 0 or v <= 0:
            return 0.0
        self.mark(o)
        if pos.pending:
            gross = pos.qty * o
            net = gross * (1 - self.limits.sell_fee)
            self.cash += net
            self.trades.append(
                dict(**asdict(pos), exit_day=d, exit_slot=t, exit_price=o, pnl=net - pos.cost)
            )
            self.pos = None
            self.mark(0.0)
            return 0.0
        self.mark(h)
        self.mark(low)
        nav = self.mark(c)
        pos.pending = self.equity.reason(c, pos.entry)
        return pos.qty * c / nav

    def session(
        self,
        panel: Panel,
        i: int,
        policy: Policy,
        *,
        legacy: bool = False,
        exit_mode: str = "policy",
    ) -> None:
        require(exit_mode in {"policy", "30", "60"}, "Invalid exit mode")
        d = panel.days[i]
        require(not self.days or d > self.days[-1]["day"], "Duplicate or unordered session")
        opening = self.nav()
        self.equity.start(opening)
        slot = None if self.pos or self.equity.frozen else 24
        exposure = 0.0
        for t in range(72):
            if slot is not None and t == slot + 1:
                choice = policy(slot)
                slot = (
                    30
                    if slot == 24
                    and choice.action == "WAIT"
                    and choice.reason in {"model", "disagreement"}
                    else None
                )
                if choice.action == "BUY" and choice.code and choice.code in panel.codes:
                    c = choice.code
                    bar = panel.bar(i, c, t)
                    self.enter(
                        d, t, c, float(bar[0]), float(bar[4]), panel.bar(i, c, t - 2), legacy
                    )
            if self.pos:
                exposure += self.process(d, t, panel.bar(i, self.pos.code, t), policy, exit_mode)
        nav = self.mark(self.pos.mark if self.pos else 0)
        self.days.append(
            dict(day=d, nav=nav, ret=nav / opening - 1, exposure=exposure / 72, dd=self.equity.mdd)
        )

    def result(self) -> dict:
        require(self.days, "Empty account")
        return dict(
            days=self.days,
            trades=self.trades,
            rejects=self.rejects,
            open=asdict(self.pos) if self.pos else None,
            mdd=self.equity.mdd,
            net=self.nav() / self.limits.initial - 1,
        )


def replay(
    panel: Panel,
    start: int,
    policy: Callable[[int], Policy],
    limits: Limits,
    *,
    exit_mode: str = "policy",
) -> dict:
    require(0 <= start < len(panel.days), "No evaluation sessions")
    account = Account(limits)
    for i in range(start, len(panel.days)):
        account.session(panel, i, policy(i), exit_mode=exit_mode)
    return account.result()
