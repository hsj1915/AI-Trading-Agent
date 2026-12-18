"""Recompute historical permission and its additive explanations, never an order."""
import json
import sys
from actions import paths,confirm,load


def inspect(name,day,sleeve):
    path,model=paths(name)
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    from src.supervisor import SLEEVES,decide,Action
    if sleeve not in SLEEVES:
        raise ValueError(sleeve)
    trace=load(path/"decisions.json")
    event=next((d for d in trace if d["day"]==day),None)
    if not event or event["model"]>day:
        raise ValueError("Invalid date")
    archive=load(model)
    record=event[sleeve]
    result=dict(day=day,strategy=sleeve,model=event["model"],prior_sessions=event["prior_sessions"],
                latest_closed_trade=record["latest_outcome"],candidate_exists=bool(record["code"]))
    for version in ("compact","expanded"):
        m=archive["folds"][event["model"]][sleeve][version]
        x=record["x"]
        valid=bool(record["code"]) and x is not None
        features=x[:len(m["w"])] if valid else None
        action=decide(m,features)
        saved=record[version]
        if action.value!=saved["action"] or saved["code"]!=(record["code"] if action is Action.RUN else ""):
            raise ValueError("Permission mismatch")
        audit=result[version]=dict(action=action.value,samples=m["n"])
        if not valid:
            audit["reason"]="missing_signal_or_evidence"
            continue
        terms=[(name,(v-u)*w/sd) for name,v,u,sd,w in zip(archive["columns"][:len(features)],
               features,m["mean"],m["sd"],m["w"],strict=True)]
        if abs(sum(x for _,x in terms)+m["bias"]-saved["net_pp"])>1e-8:
            raise ValueError("Invalid decomposition")
        audit.update(expected_pp=saved["net_pp"],intercept_pp=m["bias"],
                     contributions_pp=dict(sorted(terms,key=lambda t:-abs(t[1]))))
    return result


if __name__=="__main__":
    print(json.dumps(inspect(*sys.argv[1:]),indent=2,allow_nan=False))
