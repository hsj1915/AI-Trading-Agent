"""Descriptive percentages. Never impute missing windows as zero returns."""

import numpy as np

from .runtime import require


def windows(v: np.ndarray, k: int = 9) -> np.ndarray:
    require(k > 0, "Invalid horizon")
    z = np.cumprod(np.concatenate([np.ones((*v.shape[:-1], 1)), 1 + v], axis=-1), axis=-1)
    return (z[..., k:] / z[..., :-k] - 1) * 100


def returns(run: dict) -> np.ndarray:
    return np.array([d["ret"] for d in run["days"]])


def summary(run: dict) -> dict:
    x = returns(run)
    require(len(x) and np.isfinite(x).all(), "Missing daily results")
    w = windows(x)
    return dict(
        sessions=len(x),
        m5=float(np.median(windows(x, 5))) if len(x) >= 5 else None,
        m9=float(np.median(w)) if w.size else None,
        m10=float(np.median(windows(x, 10))) if len(x) >= 10 else None,
        win=float((w > 0).mean() * 100) if w.size else None,
        low=float(np.quantile(w, 0.1)) if w.size else None,
        mean=float(w.mean()) if w.size else None,
        nonoverlap=float(np.median(w[::9])) if w.size else None,
        net=100 * run["net"],
        mdd=100 * run["mdd"],
        count=len(run["trades"]),
        rejected=len(run["rejects"]),
        open=bool(run["open"]),
        idle=float(100 * np.mean([d["exposure"] == 0 for d in run["days"]])),
        exposure=float(100 * np.mean([d["exposure"] for d in run["days"]])),
    )


def paired(a: dict, b: dict) -> list[float] | None:
    """Circular block bootstrap on matched dates using the original seed and block size."""
    require([x["day"] for x in a["days"]] == [x["day"] for x in b["days"]], "Mismatched dates")
    x, y = returns(a), returns(b)
    n = len(x)
    if n < 9:
        return None
    ids = (
        np.random.default_rng(1915).integers(n, size=(2000, (n + 8) // 9, 1)) + np.arange(9)
    ).reshape(2000, -1)[:, :n] % n

    def median(v: np.ndarray) -> np.ndarray:
        return np.median(windows(v), axis=-1)

    return [
        float(median(x) - median(y)),
        *np.quantile(median(x[ids]) - median(y[ids]), [0.025, 0.975]).tolist(),
    ]
