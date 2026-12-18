"""Read-only comparison of an archived A06 decision and later simulated events."""
import sys
import json
from actions import paths,confirm,load
from collect import read


def inspect(name,day,time):
    path,model=paths(name)
    confirm(load(path/"checksums.json"))
    confirm(load(path/"before.json")["files"])
    from src.minutes import ARMS,clock
    from src.minutes.gate import activate
    d=next((x for x in load(path/"decisions.json") if (x["day"],x["time"])==(day,time)),None)
    if not d or d["model"]>day:
        raise ValueError("Expected a recorded decision time")
    current=load(model)["folds"][d["model"]]
    gate=activate(current,d["state"],{k:k in d["items"] for k in ARMS})
    if any(v!=d[k] for k,v in gate.items()):
        raise ValueError("Nonreproducing policy")
    ledger=read(path/"ledger.csv")
    post={}
    for policy in ("AI","SAME_TIME"):
        events=[]
        for r in ledger:
            if r["model"]!=policy:
                continue
            if not events:
                if not (r["day"]==day and r["time"]==clock(d["slot"]+1) and r["side"] in ("buy","miss")):
                    continue
            events.append(r)
            if int(r["remaining"])==0:
                break
        post[policy]=events
    return dict(at_decision=d,subsequent_simulated_events=post)


if __name__=="__main__":
    print(json.dumps(inspect(*sys.argv[1:]),indent=2,allow_nan=False))
