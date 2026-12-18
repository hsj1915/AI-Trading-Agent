"""Explain one frozen A05 day without showing future P&L or suggesting trades."""
from actions import paths, load, confirm
from collect import read
import json
import sys


def inspect(name,day):
    path,model=paths(name)
    confirm(load(path/"checksums.json"))
    confirm(load(path/"before.json")["files"])
    from src.offense import RULES, scale, guard_weight
    selected=load(path/"selection.json")
    d=next((v for v in load(path/"decisions.json") if v["day"]==day),None)
    if not d or day <= selected["last_day"] or day < d["model"]:
        raise ValueError("Expected an evaluation date")
    fitted=load(model)["folds"][d["model"]]
    orders={r["model"]:r for r in read(path/"orders.csv") if r["day"]==day}
    out={}
    for k in RULES:
        key=k+"_AG"
        signal=d[k]
        prediction=scale(fitted[k],d["state"])
        assert prediction["loss"]==signal["loss"]
        item=dict(quant_code=signal["code"],expected_loss_pp=signal["loss"],ai_weight=signal["A"])
        if key in orders:
            r=orders[key]
            cap=guard_weight(prediction["A"],float(r["cash"]),float(r["peak"]))
            assert cap==float(r["target"]) and signal["code"]==r["code"]
            item.update(final_limit=cap,requested_shares=int(r["requested"]))
        else:
            item["no_request"]="no_signal" if not signal["code"] else "inactive_or_last_day"
        out[key]=item
    return dict(mode="historical_only",day=day,fit=d["model"],primary=selected["primary"],scenarios=out)


if __name__=="__main__":
    print(json.dumps(inspect(sys.argv[1],sys.argv[2]),indent=2,allow_nan=False))
