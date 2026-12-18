"""Post-hoc bridge: lock A04's 11am candidate, apply A06 execution on the same feed."""
import sys
from actions import paths,load,confirm
from research import dump,digest
from pathlib import Path


def run(name,outname):
    path,_=paths(name)
    out,_=paths(outname)
    if out.exists():
        raise FileExistsError(out)
    confirm(load(path/"checksums.json"))
    confirm(load(path/"before.json")["files"])
    from src.market_data import Market
    from src.minutes import Minutes, CUT
    from src.minutes.execution import trade,replay
    from src.evaluation import stats
    from intraday import paired
    from collect import read
    import numpy as np
    m=Minutes(Market())
    a=m.days.index(CUT)
    b=len(m.days)-1
    recorded=load(paths("A04")[0]/"decisions.json")
    plans={p+"_"+k:{} for p in ("Q","R") for k in ("T","D")}
    skip=[]
    for row in recorded:
        if row["day"]<CUT or row["day"]>m.days[b]:
            continue
        i=m.days.index(row["day"])
        slot=24
        c=row["Q"]["code"]
        assert row["R"]["code"]==c
        if not c:
            skip.append(row["day"])
            continue
        bars=m.bars[5][i,m.ix[c],slot-12:slot]
        if not (bars[:,0]>0).all():
            skip.append(row["day"])
            continue
        close=bars[-1,3]
        trail=float(np.clip(2*(bars[:,1]-bars[:,2]).mean()/close,.006,.025))
        facts=dict(code=c,signal=float(close),trail=trail)
        for key,plan in plans.items():
            p,exit_type=key.split("_")
            plan[i,slot]=trade(row["day"],slot,p,facts,exit_type=="D",row[p]["weight"])
    windows=read(path/"windows.csv")
    actual=[float(r["net"]) for r in windows if r["model"]=="AI" and r["horizon"]=="9"]
    results={}
    for k,plan in plans.items():
        window=[replay(m,plan,i,i+8)["net"] for i in range(a,b-7)]
        results[k]=dict(sessions=len(plan),account=replay(m,plan,a,b),
                        nine=stats(window),AI_minus_reference=paired(actual,window))
        print(k,len(plan),results[k]["account"]["net"],results[k]["account"]["mdd"],
              results[k]["nine"]["median"],results[k]["nine"]["mean"])
    print("skips",skip)
    out.mkdir()
    dump(out/"summary.json",dict(results=results,skips=skip,source=digest(path/"checksums.json"),
                                  code=digest(Path(__file__))))


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2])
