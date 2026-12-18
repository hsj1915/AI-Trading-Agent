"""A05. Fixed rules own all stock choices. Only scale() uses a fitted forecast."""
from collections import defaultdict
from math import isfinite, log1p
from src.regime import CAP, BUDGET, market_state, label
from src.training import fit, predict

RULES = ("BREAK","GAP","REBOUND","PULL")
MODES = ("F","H","A","FG","HG","AG")


def scores(price, opening, prior, hour, ret5, volume):
    """Only prior closes and bars observable by 11:00 KST."""
    if hour <= 0 or volume < .75:
        return {}
    last = prior[-1]
    high = max(prior)
    strength = log1p(volume)
    values = {}
    if volume >= 1:
        if price > high:
            values["BREAK"] = (price/high-1)*strength
        if opening >= 1.01*last and price > opening:
            values["GAP"] = (price/last-1)*strength
        if ret5 <= -.05 and price > last:
            values["REBOUND"] = -ret5*hour*strength
    if ret5 >= .05 and 0 < opening < last and price > opening:
        values["PULL"] = ret5*(price/opening-1)*strength
    return values


def leaders(m, i, book):
    top = {k:(0.,"") for k in RULES}
    for code,t in book.items():
        prior = [m.daily[code][d][1] for d in m.days[i-20:i]]
        vals = scores(t["p"], m.bar(i,code,9)[0], prior, t["r"], t["r5"], t["rv"])
        for rule,score in vals.items():
            top[rule] = max(top[rule], (score,code))
    return {k:c for k,(_,c) in top.items()}


def scale(model, state):
    """No stock or strategy choice is returned. Loss units are percentage points."""
    if state is None or model is None:
        return dict(loss=None, historical=None, A=0., H=0.)
    prediction = predict(model,state)
    if not isfinite(prediction) or not isfinite(model["bias"]):
        raise ValueError("Invalid risk forecast")
    loss, mean = max(0.,prediction),model["bias"]
    def target(v):
        return CAP*(BUDGET/max(BUDGET,v))
    return dict(loss=loss,historical=mean,A=target(loss),H=target(mean))


def guard_weight(requested, cash, peak):
    """For a flat account only, using observed equity before sizing."""
    if not 0 <= requested <= CAP or not 0 < cash <= peak:
        raise ValueError("Invalid risk state")
    remaining = max(0.,cash-.90*peak)
    return min(requested,.90*remaining/(cash*.20))


def roll(m, until=None):
    training = defaultdict(list)
    books, states, picks, folds, decisions = {}, {}, {}, {}, []
    begin = m.days.index("20260102")
    stop = len(m.days) if until is None else until+1
    for i in range(20,stop):
        j = i-4
        if j in states and states[j] is not None:
            for k,c in picks[j].items():
                if not c:
                    continue
                result = label(m,j,c,books[j][c]["p"])
                if result is not None:
                    training[k].append((j,states[j],max(0.,-result)))
        book, market = m.snapshot(i)
        states[i] = market_state(m,i,market)
        picks[i] = leaders(m,i,book)
        books[i] = {c:{"p":v["p"]} for c,v in book.items()}
        if i < begin:
            continue
        day = m.days[i]
        if (i-begin)%20==0:
            version = day
            models = folds[day] = {}
            for k in RULES:
                model = fit(training[k],i) if len(training[k])>=40 else None
                if model:
                    assert model["last_label"] <= i-3
                models[k] = model
        row = dict(day=day, model=version, state=states[i])
        for k in RULES:
            code = picks[i][k] if states[i] is not None else ""
            forecast = scale(models[k],states[i])
            if not code:
                forecast.update(A=0.,H=0.)
            row[k] = dict(code=code,F=CAP if code else 0.,**forecast)
        decisions.append(row)
    return folds, decisions, books


def streams(m, decisions):
    streams = {}
    for k in RULES:
        for mode in MODES:
            plan, weights = {}, {}
            for d in decisions:
                i=m.days.index(d["day"])
                weight = d[k][mode[0]]
                weights[i] = weight
                plan[i] = d[k]["code"] if weight else ""
            streams[k+"_"+mode] = (plan,weights,mode.endswith("G"))
    return streams
