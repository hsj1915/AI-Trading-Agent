"""A04: market-only decisions and deterministic binding. No individual stock scores."""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import numpy as np

from src.risk import validate
from src.simulation import START, fees, example, order
from src.strategies import candidates
from src.training import fit, predict, FEATURES

ARMS = ("sector", "momentum")
POLICIES = ("Q", "S", "R", "SR", "R0", "SR0")
COLUMNS = FEATURES + ["index_return5", "index_drawdown20", "index_sd10"]
BUDGET = .50
CAP = .45


@dataclass(frozen=True)
class Allocation:
    strategy: str
    weight: float


def market_state(m, i, state):
    if state is None or i < 20:
        return None
    closes = np.array([m.bench[day][1] for day in m.days[i-20:i]])
    if not np.isfinite(closes).all() or min(closes) <= 0:
        return None
    prices = closes[-11:]
    x = [*state, closes[-1]/closes[-6]-1, closes[-1]/closes.max()-1,
         np.std(np.diff(prices)/prices[:-1])]
    return list(map(float,x)) if len(x)==len(COLUMNS) and np.isfinite(x).all() else None


def train(history, i):
    models = {target:fit(history[target],i) for target in ("spread", *ARMS)}
    assert all(model["last_label"] <= i-3 for model in models.values())
    return models


def forecast(models, x):
    if x is None:
        return None
    values = {k:predict(model,x) for k,model in models.items()}
    if not all(isfinite(v) for v in values.values()):
        return None
    return dict(spread=values["spread"],
                losses={arm:max(0.,values[arm]) for arm in ARMS},
                historical={arm:models[arm]["bias"] for arm in ARMS})


def allocate(policy, available, estimates):
    """Consumes strategy flags and aggregate model output. Never takes a security ID."""
    cash = Allocation("cash",0.)
    if policy not in POLICIES or set(available) != set(ARMS):
        raise ValueError("Invalid strategy interface")
    if any(type(v) is not bool for v in available.values()):
        raise ValueError("Only boolean strategy availability is allowed")
    if not any(available.values()) or estimates is None:
        return cash
    if not isfinite(estimates["spread"]):
        return cash
    strategy = "sector" if available["sector"] else "momentum"
    if policy in ("S","SR","SR0") and available["momentum"] and estimates["spread"]>0:
        strategy = "momentum"
    weight = CAP
    if policy not in ("Q","S"):
        key = "historical" if policy.endswith("0") else "losses"
        risk = estimates[key][strategy]
        if not isfinite(risk) or risk < 0:
            return cash
        weight *= BUDGET/max(BUDGET, risk)
    return Allocation(strategy, weight)


def bind(allocation, picks):
    """The only mapping from an allocation to an executable candidate."""
    if allocation.strategy == "cash" and allocation.weight == 0:
        return ""
    if (allocation.strategy not in ARMS or not 0 < allocation.weight <= CAP
            or not picks.get(allocation.strategy)):
        raise ValueError("Invalid allocation")
    return picks[allocation.strategy]


def label(m, i, code, signal):
    net, filled = example(m,i,code,signal)
    if net is None or not filled:
        return net
    bar = m.bar(i,code,12)
    value = order(START,signal,bar)*bar[0]*(1+fees(0)[0])
    return float(100*net*value/START)


def roll(m, until=None):
    history, books, inputs = defaultdict(list), {}, {}
    plans, weights = defaultdict(dict), defaultdict(dict)
    checkpoints, decisions = {}, []
    begin = m.days.index("20260102")
    stop = len(m.days) if until is None else until+1
    for i in range(20,stop):
        j = i-4
        if j in inputs:
            old_x, old_picks = inputs[j]
            realized = {}
            for arm,c in old_picks.items():
                if c and old_x is not None:
                    y = label(m,j,c,books[j][c]["p"])
                    if y is not None:
                        realized[arm] = y
                        history[arm].append((j,old_x,max(0.,-y)))
            if len(realized)==2:
                spread = realized["momentum"]-realized["sector"]
                history["spread"].append((j,old_x,spread))
        book, state = m.snapshot(i)
        x = market_state(m,i,state)
        ranked = candidates(book)
        picks = {arm:next(iter(ranked[arm]),"") for arm in ARMS}
        # Retain the historical pool for legacy simulation only; not supplied to the policy.
        pool = set(ranked["sector"][:3]+ranked["momentum"][:4])
        books[i] = {c:{"p":book[c]["p"]} for c in pool}
        inputs[i] = x, picks
        if i < begin:
            continue
        day = m.days[i]
        if (i-begin)%20 == 0:
            version = day
            checkpoints[version] = train(history,i)
        estimates = forecast(checkpoints[version],x)
        available = {a:bool(c) for a,c in picks.items()}
        row = dict(day=day,model=version,state=x,picks=picks,estimates=estimates)
        for policy in POLICIES:
            allocation = allocate(policy,available,estimates)
            c = bind(allocation,picks)
            plans[policy][i] = c
            weights[policy][i] = allocation.weight
            row[policy] = dict(strategy=allocation.strategy,weight=allocation.weight,code=c)
        assert row["Q"]["code"]==row["R"]["code"]==row["R0"]["code"]
        assert row["S"]["code"]==row["SR"]["code"]==row["SR0"]["code"]
        decisions.append(row)
    return checkpoints, decisions, books, plans, weights


def sized_order(cash, signal, bar, weight):
    from src.risk import size
    if not (0 < weight <= CAP):
        raise ValueError("Unsafe allocation")
    buying_power = cash*(weight/CAP)
    limit, requested = size(buying_power,signal)
    if requested:
        validate(cash,signal,limit,requested)
    return order(buying_power, signal, bar), requested
