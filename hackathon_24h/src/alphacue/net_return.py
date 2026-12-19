"""Two conditional 30-minute return targets, in basis points of deployed capital."""

from dataclasses import dataclass

import numpy as np

from .market import Panel, features
from .risk import Limits
from .runtime import require


@dataclass(frozen=True)
class Sample:
    day: int
    slot: int
    code: str
    x: tuple[float, ...]
    net: float


def snapshot(panel: Panel, i: int, t: int) -> dict[str, dict]:
    """Only completed bars. Keep the old feature list for candidate screening."""
    rows = features(panel, i, t)
    if not rows:
        return rows
    market = float(np.median([v["x"][3] for v in rows.values()]))
    for code, row in rows.items():
        b = panel.bars[i, panel.codes.index(code), t - 12 : t]
        rv = float(np.linalg.norm(np.log(b[:, 3] / b[:, 0])))
        drawdown = float(b[-1, 3] / b[:, 1].max() - 1)
        row["predictors"] = (*row["x"], rv, drawdown, market)
    return rows


def outcome(panel: Panel, i: int, t: int, code: str, lim: Limits) -> float | None:
    """Label observed fills only. A missing exit is never marked as a flat trade."""
    require(1 <= t < 65, "Insufficient forward window")
    bars = panel.bars[i, panel.codes.index(code)]
    prior = bars[t - 1]
    cap = prior[3] * (1 + lim.gap)
    entry = bars[t + 1, 0]
    if (
        entry <= 0
        or entry > cap
        or not lim.size(lim.initial, cap, prior[4])
        or bars[t + 1, 4] * lim.volume < 1
    ):
        return None
    pending = False
    for k in range(t + 1, t + 8):
        if bars[k, 4] <= 0:
            continue
        if pending or k == t + 7:
            proceeds = bars[k, 0] * (1 - lim.sell_fee)
            return float(10000 * (proceeds / (entry * (1 + lim.buy_fee)) - 1))
        pending = bars[k, 3] <= entry * (1 - lim.stop)
    return None


def observations(panel: Panel, i: int, lim: Limits) -> list[Sample]:
    examples = []
    for t in (24, 30):
        for code, f in snapshot(panel, i, t).items():
            y = outcome(panel, i, t, code, lim)
            if y is not None:
                examples.append(Sample(i, t, code, f["predictors"], y))
    return examples


def fit(records: list[Sample], asof: int) -> dict:
    """Fit an unpenalized intercept and two standardized ridge regressions."""
    rows = [r for r in records if r.day <= asof - 2]
    require(len({r.day for r in rows}) >= 10 and len(rows) >= 200, "Short history")
    x = np.asarray([r.x for r in rows], dtype=float)
    y = np.asarray([r.net for r in rows], dtype=float)
    require(np.isfinite(x).all() and np.isfinite(y).all(), "Invalid training values")
    targets = np.column_stack((y, np.maximum(-y, 0)))
    mu, scale = x.mean(0), np.maximum(x.std(0), 1e-7)
    z = np.column_stack((np.ones(len(x)), np.clip((x - mu) / scale, -5, 5)))
    penalty = np.diag([0.0] + [0.1 * len(rows)] * x.shape[1])
    w = np.linalg.solve(z.T @ z + penalty, z.T @ targets)
    return dict(
        last=max(r.day for r in rows),
        n=len(rows),
        mu=mu.tolist(),
        scale=scale.tolist(),
        weights=w.tolist(),
    )


def predict(model: dict, row: dict, asof: int) -> dict:
    require(model["last"] <= asof - 2, "Model is not available yet")
    x = np.asarray(row["predictors"])
    z = np.clip((x - model["mu"]) / model["scale"], -5, 5)
    net, loss = np.r_[1.0, z] @ model["weights"]
    require(np.isfinite([net, loss]).all(), "Invalid prediction")
    # Both E[loss] >= 0 and E[loss] >= -E[return] hold for the two labels.
    loss = max(0.0, -float(net), float(loss))
    return dict(net=float(net), loss=loss, score=float(net) - 0.25 * loss)
