"""Read-only audit of competing 11:00 proposals. This module has no order route."""
from actions import paths, load, confirm
import sys
import json


def review_day(day, version, model, items):
    from src.action_policy import POLICIES, COLUMNS, recommend, scale
    import numpy as np

    if version > day:
        raise ValueError("Forecast date precedes model")
    if len(items) > 2 or "cash" in items:
        raise ValueError("Expected primary and at most one eligible substitute")
    codes = list(items)
    baseline = codes[0] if codes else "cash"
    result = dict(day=day, model=version, mode="observe_only", original=baseline,
                  backup=codes[1] if len(codes)>1 else None, proposals={})
    for policy in POLICIES:
        vote = recommend(model, items, policy)
        chosen = vote["code"] or "cash"
        comparison = baseline if chosen != baseline else "cash"
        def design(c):
            if c == "cash":
                return np.zeros(len(COLUMNS)+1)
            return scale(items[c], model["mean"], model["sd"])
        terms = (design(chosen)-design(comparison)) * model[policy]
        gap = vote["scores"][chosen]-vote["scores"][comparison]
        if not np.isclose(terms.sum(),gap):
            raise ValueError("Contribution mismatch")
        effects = sorted(zip(COLUMNS+["intercept"],terms), key=lambda t:-abs(t[1]))
        result["proposals"][policy] = dict(**vote, relative_to=comparison, gap=gap,
                contributions={k:float(v) for k,v in effects if v != 0.})
    actions = [r["action"] for r in result["proposals"].values()]
    result["review"] = ("NO_MENU" if not codes else "DISAGREEMENT" if actions[0]!=actions[1]
                        else "BOTH_SWITCH" if actions[0]=="SWITCH" else "SAME_ACTION")
    return result


def audit(name, requested_day):
    path, model_path = paths(name)
    confirm(load(path/"checksums.json"))
    confirm(load(path/"before.json")["files"])
    from src.market_data import Market
    from src.agent import walk
    from src.action_policy import menu, POLICIES
    folds = load(model_path)["folds"]
    trace = load(path/"decisions.json")
    if requested_day not in {d["day"] for d in trace}:
        raise ValueError("Not a recorded signal date")
    m = Market()
    i = m.days.index(requested_day)
    _, books, logs, *_ = walk(m, until=i)
    for d in trace:
        j = m.days.index(d["day"])
        if j > i:
            break
        version = d["model"]
        if folds[version]["last_label"] > j-3:
            raise ValueError("Training cutoff violation")
        report = review_day(d["day"], version, folds[version], menu(books[j],logs[j]))
        for a in POLICIES:
            actual = report["proposals"][a]
            if any(actual[k]!=v for k,v in d[a].items()):
                raise ValueError("Proposal differs from sealed record")
        if i == j:
            return report


if __name__=="__main__":
    print(json.dumps(audit(sys.argv[1],sys.argv[2]), indent=2, allow_nan=False))
