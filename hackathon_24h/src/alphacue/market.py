"""Causal features over KST bars. Slot t only observes slots [0, t)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .risk import settings
from .runtime import day, owned, require


@dataclass(frozen=True)
class Panel:
    bars: np.ndarray
    days: tuple[str, ...]
    codes: tuple[str, ...]
    sectors: tuple[str, ...]

    def __post_init__(self) -> None:
        b = self.bars
        require(self.days and tuple(sorted(set(self.days))) == self.days, "Dates out of order")
        for d in self.days:
            day(d)
        require(
            self.codes
            and len(set(self.codes)) == len(self.codes) == len(self.sectors)
            and all(isinstance(c, str) and c.strip() for c in self.codes + self.sectors),
            "Invalid securities",
        )
        require(
            b.shape == (len(self.days), len(self.codes), 72, 5), "Expected [day, stock, 72, OHLCV]"
        )
        o, h, low, c, v = np.moveaxis(b, -1, 0)
        valid = (v >= 0) & (low > 0) & (low <= np.minimum(o, c)) & (h >= np.maximum(o, c))
        require(
            np.isfinite(b).all() and (valid | (b == 0).all(-1)).all(),
            "Invalid OHLCV or partial missing bar",
        )

    @classmethod
    def load(cls, path: Path) -> "Panel":
        with np.load(owned(path), allow_pickle=False) as f:
            require(
                all(
                    f[k].ndim == 1 and f[k].dtype.kind == "U" for k in ("days", "codes", "sectors")
                ),
                "Use Unicode vectors",
            )
            return cls(
                f["bars"].astype(float),
                tuple(f["days"].tolist()),
                tuple(f["codes"].tolist()),
                tuple(f["sectors"].tolist()),
            )

    def bar(self, i: int, c: str, t: int) -> np.ndarray:
        return self.bars[i, self.codes.index(c), t]

    def eligible(self, i: int) -> list[int]:
        cfg = settings("universe")
        n = cfg["history"]
        if i < n:
            return []
        prior = self.bars[i - n : i]
        turnover = (prior[..., 3] * prior[..., 4]).sum(-1)
        valid = np.flatnonzero((turnover > 0).all(0) & (turnover.mean(0) >= cfg["min_turnover"]))
        return sorted(
            map(int, valid), key=lambda j: (-float(turnover[:, j].mean()), self.codes[j])
        )[: cfg["limit"]]


def features(panel: Panel, i: int, t: int) -> dict[str, dict]:
    """Use completed bars, trailing relative volume and a peer group excluding self."""
    require(0 <= i < len(panel.days) and 12 <= t <= 72, "Invalid observation")
    a = panel.bars[i, :, :t]
    indices = panel.eligible(i)
    good = [j for j in indices if a[j, -1, 4] > 0 and a[j, -12:, 0].min() > 0]
    if len(good) < 2:
        return {}
    z = a[:, -1, 3]
    r = z[good] / a[good, -6, 0] - 1
    groups = np.array([panel.sectors[j] for j in good])
    ans = {}
    for k, j in enumerate(good):
        peers = groups == groups[k]
        peers[k] = False
        hist = panel.bars[max(0, i - 20) : i, j, t - 3 : t]
        amounts = (hist[:, :, 3] * hist[:, :, 4]).sum(axis=1)
        amounts = amounts[amounts > 0]
        if len(amounts) < 10:
            continue
        b = a[j]
        vol = b[:, 4]
        vw = (vol * b[:, 3]).sum() / vol.sum()
        rel = r[k] - np.median(r[peers] if peers.sum() >= 3 else np.delete(r, k))
        rv = (vol[-3:] @ b[-3:, 3]) / np.median(amounts)
        x = [rel, np.log1p(rv), z[j] / vw - 1, r[k], z[j] / b[-3, 0] - 1, z[j] / b[-1, 0] - 1]
        if not np.isfinite(x).all():
            continue
        ans[panel.codes[j]] = dict(
            x=list(map(float, x)),
            rv=float(rv),
            price=float(z[j]),
            volume=int(vol[-1]),
            sector=str(groups[k]),
            peers=int(peers.sum()),
            amount=float(vol[-12:] @ b[-12:, 3]),
        )
    return ans


def candidates(snapshot: dict[str, dict]) -> list[str]:
    """Deterministic sector leader, positive momentum, volume surge and relative strength."""
    if not snapshot:
        return []
    liquid = sorted(snapshot, key=lambda c: (-snapshot[c]["rv"], c))
    rel = sorted(snapshot, key=lambda c: (-snapshot[c]["x"][0], c))
    positive = [c for c, z in snapshot.items() if z["x"][3] > 0 and z["rv"] >= 1]
    leaders = [c for c in positive if snapshot[c]["peers"] >= 4]
    trend = sorted(positive, key=lambda c: (-snapshot[c]["x"][3] * np.log1p(snapshot[c]["rv"]), c))
    sector = sorted(
        leaders,
        key=lambda c: (-(snapshot[c]["x"][3] - snapshot[c]["x"][0]), -snapshot[c]["amount"], c),
    )
    return list(dict.fromkeys(sector[:1] + trend[:1] + liquid[:1] + rel[:1] + liquid[1:5]))[:5]
