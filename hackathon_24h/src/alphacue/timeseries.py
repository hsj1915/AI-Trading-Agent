"""Train and score the six-factor sector-relative logistic classifier."""

from collections.abc import Iterator

import numpy as np

from .market import Panel, features
from .runtime import require

Record = tuple[int, int, str, list[float], int]


def training(panel: Panel, i: int, t: int, snapshot: dict[str, dict]) -> Iterator[Record]:
    returns = {}
    for c in snapshot:
        bars = panel.bars[i, panel.codes.index(c), t + 1 : t + 8]
        if len(bars) == 7 and bars[:, 0].min() > 0 and bars[0, 4] and bars[-1, 4]:
            returns[c] = bars[-1, 0] / bars[0, 0] - 1
    for c, r in returns.items():
        peers = [
            v
            for k, v in returns.items()
            if k != c and snapshot[k]["sector"] == snapshot[c]["sector"]
        ]
        if len(peers) >= 3:
            yield (i, t + 7, c, snapshot[c]["x"], int(r - np.median(peers) > 0.003))


def fit(records: list[Record], i: int) -> dict | None:
    rows = [x for x in records if x[0] <= i - 2]
    if len(set(x[0] for x in rows)) < 10 or len(rows) < 200:
        return None
    X = np.asarray([x[3] for x in rows])
    y = np.array([x[4] for x in rows])
    if set(y) != {0, 1} or not np.isfinite(X).all():
        return None
    mu = X.mean(0)
    scale = np.maximum(X.std(0), 1e-7)
    Z = np.c_[np.ones(len(X)), np.clip((X - mu) / scale, -5, 5)]
    w = np.zeros(Z.shape[1])
    penalty = np.diag([0] + [30] * (len(w) - 1))
    for _ in range(10):
        p = 1 / (1 + np.exp(-Z @ w))
        w -= np.linalg.solve((Z.T * (p * (1 - p))) @ Z + penalty, Z.T @ (p - y) + penalty @ w)
    if not np.isfinite(w).all():
        return None
    return dict(
        mu=mu.tolist(),
        scale=scale.tolist(),
        w=w.tolist(),
        base=float(y.mean()),
        n=len(rows),
        last=max(x[0] for x in rows),
    )


def score(model: dict, f: dict) -> float:
    z = np.clip((np.array(f["x"]) - model["mu"]) / model["scale"], -5, 5)
    p = float(1 / (1 + np.exp(-np.r_[1, z] @ model["w"])))
    require(np.isfinite(p), "Invalid probability")
    return p


def train(panel: Panel, cutoff: int, *, screen: bool = True) -> dict:
    """Reject sparse and one-class histories. Never fit on the decision day."""
    records: list[Record] = []
    for i in range(10, cutoff - 1):
        for t in (24, 30):
            records.extend(training(panel, i, t, features(panel, i, t, screen=screen)))
    model = fit(records, cutoff)
    if model is None:
        raise ValueError("Need two classes, ten training days, 200 rows and three sector peers")
    return model


def experiment(panel: Panel, *, screen: bool = True) -> dict:
    cutoff = len(panel.days) - 1
    model = train(panel, cutoff, screen=screen)
    latest = features(panel, cutoff, 24, screen=screen)
    require(latest, "No tradable snapshot")
    return dict(
        model=model,
        decision_day=cutoff,
        probabilities={c: score(model, f) for c, f in latest.items()},
    )
