"""Inspect the no-replacement pipeline. Never submits orders or exposes an override."""
from actions import paths, confirm, load
import sys
import json


def report(models, state, available):
    from src.regime import COLUMNS, allocate, forecast
    forecasts = forecast(models, state)
    def explain(key):
        model = models[key]
        terms = [(n,(x-mu)/sd*w) for n,x,mu,sd,w in
                 zip(COLUMNS,state,model["mean"],model["sd"],model["w"],strict=True)]
        return dict(training_mean_pp=model["bias"],
                    contributions_pp=dict(sorted(terms,key=lambda t:-abs(t[1]))))
    def scenario(policy):
        allocation = allocate(policy,available,forecasts)
        arm = allocation.strategy
        if arm=="cash":
            return dict(strategy=arm,weight=0.)
        return dict(strategy=arm,weight=allocation.weight,
                    expected_downside_pp=forecasts["losses"][arm],loss_model=explain(arm))
    return dict(mode="offline_review", risk_on_quant=scenario("R"),
                strategy_and_risk=scenario("SR"),
                momentum_minus_sector_pp=forecasts["spread"] if forecasts else None,
                strategy_model=explain("spread") if forecasts else None)


def inspect(name, day):
    path, model = paths(name)
    confirm(load(path/"checksums.json"))
    confirm(load(path/"before.json")["files"])
    from src.regime import ARMS
    trace = load(path/"decisions.json")
    folds = load(model)["folds"]
    for t in trace:
        if t["day"]!=day:
            continue
        if t["model"]>day:
            raise ValueError("Future weights")
        available = {a:bool(t["picks"][a]) for a in ARMS}
        view = report(folds[t["model"]],t["state"],available)
        for name,k in (("risk_on_quant","R"),("strategy_and_risk","SR")):
            if any(view[name][key]!=t[k][key] for key in ("strategy","weight")):
                raise ValueError("Decision does not reproduce")
        # The policy sees only flags. Display the picks after verifying the sealed proposals.
        return dict(day=day,version=t["model"],quant_first=t["picks"],**view)
    raise ValueError("No recorded date")


if __name__=="__main__":
    print(json.dumps(inspect(sys.argv[1],sys.argv[2]),indent=2,allow_nan=False))
