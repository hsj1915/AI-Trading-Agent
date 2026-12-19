"""Deterministic order limits. An LLM can never increase a limit."""

import math
import tomllib
from dataclasses import asdict, dataclass
from pathlib import Path

from .runtime import owned, require


def settings(section: str) -> dict:
    with owned(Path(__file__).with_name("config.toml")).open("rb") as f:
        return tomllib.load(f)[section]


@dataclass(frozen=True)
class Limits:
    initial: int
    weight: float
    risk: float
    volume: float
    gap: float
    stop: float
    daily_loss: float
    freeze: float
    emergency: float
    buy_fee: float
    sell_fee: float

    def __post_init__(self) -> None:
        require(
            all(math.isfinite(n) and n > 0 for n in asdict(self).values()), "Invalid risk value"
        )
        require(
            self.weight <= 0.20
            and self.risk <= 0.005
            and self.volume <= 0.01
            and self.gap <= 0.02
            and self.stop <= 0.03
            and self.daily_loss <= 0.02
            and self.freeze <= 0.08
            and self.freeze < self.emergency <= 0.10
            and self.buy_fee + self.sell_fee < 0.1,
            "Unsafe limits",
        )

    @classmethod
    def load(cls) -> "Limits":
        return cls(**settings("portfolio"))

    def size(self, nav: float, price: float, volume: float) -> int:
        if not all(math.isfinite(v) and v > 0 for v in (nav, price, volume)):
            return 0
        return math.floor(
            min(
                nav * self.weight / (price * (1 + self.buy_fee)),
                nav * self.risk / price / (self.stop + self.buy_fee + self.sell_fee),
                volume * self.volume,
                nav / (price * (1 + self.buy_fee)),
            )
        )


@dataclass
class Equity:
    limits: Limits
    peak: float
    opening: float
    mdd: float = 0.0
    frozen: bool = False
    daily_block: bool = False

    def start(self, nav: float) -> None:
        self.opening = nav
        self.daily_block = False

    def mark(self, nav: float) -> None:
        require(math.isfinite(nav) and nav >= 0, "Invalid NAV")
        self.peak = max(self.peak, nav)
        self.mdd = max(self.mdd, 1 - nav / self.peak)
        self.daily_block |= nav <= self.opening * (1 - self.limits.daily_loss)
        self.frozen |= nav <= self.peak * (1 - self.limits.freeze)

    def reason(self, price: float, entry: float) -> str | None:
        if self.mdd + 1e-12 >= self.limits.emergency:
            return "emergency"
        if price <= entry * (1 - self.limits.stop):
            return "stop"
        return None
