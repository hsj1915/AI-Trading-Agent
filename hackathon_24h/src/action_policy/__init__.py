"""One decision at 11:00. No prices after the signal or broker access in recommend()."""
from itertools import combinations

import numpy as np

from src.training import FEATURES, EXTRA, vector
from src.strategies import valid
from src.simulation import START, example, order, fees

POLICIES = ("LTR", "EV")
COLUMNS = FEATURES + EXTRA + ["switch", "breadth_x_hour", "log_rvol_x_peer_breadth"]


def menu(book, log):
    """Same actionable opportunity set as F, before the learned strategy gate."""
    primary = log["first"]["Q"]
    if not primary or len(book[primary]["simids"]) != 24:
        return {}
    backup = next((c for c in log["pool"] if book[c]["g"] != book[primary]["g"]
                   and valid(book[c])), "")
    items = {}
    for c in (primary, backup):
        if c:
            t = book[c]
            x = vector(t, log["state"])
            items[c] = x + [float(c != primary), x[1]*t["r"], np.log(t["rv"])*t["breadth"]]
    return items


def payoff(m, i, c, signal):
    """Net P&L as percentage of START, not of the invested part."""
    net, filled = example(m, i, c, signal)
    if net is None:
        return None
    if not filled:
        return 0.
    bar = m.bar(i, c, 12)
    qty = order(START, signal, bar)
    return float(100 * net * qty * bar[0] * (1+fees(0)[0]) / START)


def scale(x, mean, sd):
    return np.r_[np.clip((np.asarray(x)-mean)/sd, -5, 5), 1.]


def logistic_loss(w, x, y, weights):
    score = x @ w
    return float(weights @ (np.logaddexp(0, score)-y*score) + 3.75*(w @ w))


def pairwise_rank(x, y, weights):
    """Linear pairwise logistic ranker with a regularized Newton update."""
    target = .5 + .5*np.sign(y)
    w = np.zeros(x.shape[1])
    for _ in range(40):
        s = x @ w
        p = np.exp(-np.logaddexp(0, -s))
        grad = x.T @ (weights*(p-target)) + 7.5*w
        if np.linalg.norm(grad, np.inf) < 1e-7:
            return w
        hess = (x.T * (weights*p*(1-p))) @ x + 7.5*np.eye(len(w))
        delta = np.linalg.solve(hess, grad)
        old = logistic_loss(w, x, target, weights)
        for k in range(24):
            step = 2.**(-k)
            trial = w-step*delta
            if logistic_loss(trial, x, target, weights) <= old-1e-4*step*(delta @ grad)+1e-12:
                w = trial
                break
        else:
            raise ArithmeticError("No descent in rank fit")
    raise ArithmeticError("Rank fit failed to converge")


def fit_actions(history, today):
    """history contains (signal index, [(features, known payoff), ...])."""
    mature = [(j, rows) for j, rows in history if rows and j+1 <= today-3]
    if len(mature) < 40:
        raise ValueError("Insufficient mature trading dates")
    raw = np.array([features for _, rows in mature for features, _ in rows])
    mean, sd = raw.mean(0), np.maximum(raw.std(0), 1e-8)
    design, gaps, mass = [], [], []
    for _, rows in mature:
        options = [(scale(features, mean, sd), value) for features, value in rows]
        options.append((np.zeros(raw.shape[1]+1), 0.))
        pairs = list(combinations(options, 2))
        for (a, u), (b, v) in pairs:
            design.append(a-b)
            gaps.append(u-v)
            mass.append(1./len(pairs))
    x, y, weights = map(np.asarray, (design, gaps, mass))
    if not all(np.isfinite(z).all() for z in (x, y)):
        raise ValueError("Non-finite data")
    ltr = pairwise_rank(x, y, weights)
    ev = np.linalg.solve((x.T*weights) @ x + 30*np.eye(x.shape[1]), x.T @ (weights*y))
    return dict(days=len(mature), stocks=len(raw), pairs=len(y), ties=int((y == 0).sum()),
                last_label=max(j+1 for j, _ in mature), mean=mean.tolist(), sd=sd.tolist(),
                LTR=ltr.tolist(), EV=ev.tolist())


def recommend(model, items, policy):
    """Return separate proposals. No cross-policy fallback or mixing of score units."""
    if policy not in POLICIES:
        raise ValueError(policy)
    codes = list(items)
    unit = "rank_score" if policy == "LTR" else "account_pp"
    scores = {"cash": 0.}
    for code, x in items.items():
        value = float(scale(x, model["mean"], model["sd"]) @ model[policy])
        if not np.isfinite(value):
            raise ValueError("Invalid estimate")
        scores[code] = value
    best = max(scores, key=scores.get)
    action = "HOLD" if best == "cash" else "KEEP" if best == codes[0] else "SWITCH"
    return dict(code="" if best == "cash" else best, action=action, scores=scores,
                unit=unit, evidence="no_eligible_base" if not items else "highest_score")


def run_policies(m, replay):
    plans, books, logs, checkpoints = replay[:4]
    history, folds, trace = [], {}, []
    for i in range(24, max(logs)+1):
        # Read outcomes only when the embargo following the exit has passed.
        j = i-4
        rows = []
        for c, x in menu(books[j], logs[j]).items():
            y = payoff(m, j, c, books[j][c]["p"])
            if y is not None:
                rows.append((x, y))
        history.append((j, rows))
        if i not in plans["Q"]:
            continue
        day = m.days[i]
        if day in checkpoints:
            version = day
            folds[day] = fit_actions(history, i)
        model = folds[version]
        assert model["last_label"] <= i-3
        items = menu(books[i], logs[i])
        record = dict(day=day, model=version, Q=plans["Q"][i], D=plans["D"][i],
                      F=plans["F"][i], arm=logs[i]["arm"], eligible=list(items))
        assert not record["F"] or record["F"] in items
        for policy in POLICIES:
            rec = recommend(model, items, policy)
            plans[policy][i] = rec["code"]
            record[policy] = rec
        trace.append(record)
    return folds, trace
