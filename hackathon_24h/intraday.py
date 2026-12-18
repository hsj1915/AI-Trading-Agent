"""A06 offline training, execution, and identical-calendar controls."""
from actions import paths,load,confirm
from research import dump,save,digest,KST
from ownership import ROOT
from collect_minutes import MANIFEST
from collections import Counter
import datetime
import sys


def inputs():
    from aggressive import inputs as previous
    hashes=previous()
    path,_=paths("A05")
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    for p in (path/"decisions.json",path/"checksums.json",MANIFEST,ROOT/"config/A06.md"):
        hashes[str(p.relative_to(ROOT))]=digest(p)
    if digest(ROOT/"config/A06.md")!=(ROOT/"config/A06.sha256").read_text().strip().lower():
        raise ValueError("Protocol changed")
    return hashes


def controls(m):
    from src.offense import streams
    from src.offense.replay import simulate
    from src.minutes import CUT
    from aggressive import add_baselines
    old=m.market
    trace=load(paths("A05")[0]/"decisions.json")
    options=streams(old,trace)
    add_baselines(old,options,trace)
    books={}
    offset=old.days.index(m.days[0])
    for day in m.days[m.days.index(CUT):]:
        j=old.days.index(day)
        assert j-offset==m.days.index(day)
        books[j]=old.snapshot(j)[0]
    def runner(name):
        plan,w,guard=options[name]
        def run(i,j,extra=0.,ledger=None,curve=None):
            return simulate(old,plan,books,w,i+offset,j+offset,extra=extra,guard=guard,
                            log=ledger,curve=curve)
        return run
    return {k:runner(k) for k in ("Q","R","R_G","R0_G","SR","BREAK_AG","GAP_AG")}


def paired(a,b):
    import numpy as np
    a,b=np.asarray(a),np.asarray(b)
    assert a.shape==b.shape
    rng=np.random.default_rng(1915)
    starts=rng.integers(len(a),size=(2000,(len(a)+8)//9,1))
    ix=(starts+np.arange(9)).reshape(2000,-1)[:,:len(a)]%len(a)
    d=np.median(a[ix],axis=1)-np.median(b[ix],axis=1)
    return dict(diff=np.median(a)-np.median(b),ci=np.quantile(d,[.025,.975]).tolist(),
                higher=int((a>b).sum()),lower=int((a<b).sum()),mean=(a-b).mean())


def matched(m,trace,plans,start,end):
    """Post-hoc matched requested activity and weight, not a deployable strategy."""
    from src.minutes.execution import replay,trade
    from src.evaluation import stats
    import numpy as np
    rng=np.random.default_rng(1915)
    available=[s for s in trace if s["items"]]
    original=[t["weight"] for t in plans["AI"].values()]
    nets=[]
    for _ in range(200):
        test={}
        for j,w in zip(rng.choice(len(available),size=len(original),replace=False),rng.permutation(original)):
            s=available[j]
            a=str(rng.choice(list(s["items"])))
            i=m.days.index(s["day"])
            test[i,s["slot"]]=trade(s["day"],s["slot"],a,s["items"][a],True,float(w))
        nets.append(replay(m,test,start,end)["net"])
    return dict(requests=len(original),random_net=stats(nets))


def evaluate(m,research):
    import numpy as np
    from src.minutes import ARMS,CUT
    from src.minutes.execution import replay
    from src.evaluation import stats
    _,trace,plans=research
    start=m.days.index(CUT)
    end=len(m.days)-1
    runs={k:(lambda i,j,plan=plan,**kw: replay(m,plan,i,j,**kw)) for k,plan in plans.items()}
    runs.update(controls(m))
    results,series={},{}
    windows,ledger,curve,prior=[],[],[],[]
    for name,run in runs.items():
        log,eq=[],[]
        account=run(start,end,ledger=log,curve=eq)
        (ledger if name in plans else prior).extend(dict(model=name,**r) for r in log)
        curve.extend(dict(model=name,day=r["day"],nav=r["nav"],qty=r["qty"]) for r in eq)
        current=results[name]=dict(account=account,stress=run(start,end,extra=.001))
        for n,cost in ((5,0.),(9,0.),(10,0.),(9,.001)):
            tag="9_stress" if cost else str(n)
            sample=[run(i,i+n-1,extra=cost) for i in range(start,end-n+2)]
            vals=[r["net"] for r in sample]
            current[tag]=dict(**stats(vals),mean_buys=np.mean([r["buys"] for r in sample]),
                              residual=sum(int(r["residual"]>0) for r in sample),
                              nonoverlap=stats(vals[::n]))
            windows.extend(dict(model=name,horizon=tag,start=m.days[start+i],net=r["net"],
                                mdd=r["mdd"],buys=r["buys"],residual=r["residual"]) for i,r in enumerate(sample))
            if tag=="9":
                series[name]=vals
    pairs=[("AI",k) for k in series if k!="AI"]
    pairs.extend([(a+"_D",a+"_T") for a in ARMS]+[("GATE","GLOBAL")])
    comparisons={a+"-"+b:paired(series[a],series[b]) for a,b in pairs}
    groups={}
    for s in trace:
        groups.setdefault(s["regime"],Counter())[s["arm"] or "cash"]+=1
    return dict(start=m.days[start],end=m.days[end],sessions=end-start+1,results=results,
                paired=comparisons,activation=groups,matched=matched(m,trace,plans,start,end),
                quality=dict(counts=m.counts,audit=m.audit,
                    instruments={str(n):int((a[:,:,:,0].max(axis=(0,2))>0).sum()) for n,a in m.bars.items()})),dict(
                    ledger=ledger,legacy=prior,equity=curve,windows=windows)


def build():
    from src.market_data import Market
    from src.minutes import Minutes
    from src.minutes.gate import roll
    m=Minutes(Market())
    return m,roll(m)


def run(name):
    path,model=paths(name)
    if path.exists() or model.exists():
        raise FileExistsError(name)
    hashes=inputs()
    from src.minutes import FEATURES
    path.mkdir()
    dump(path/"before.json",dict(time=datetime.datetime.now(KST).isoformat(),files=hashes))
    m,research=build()
    folds,trace,plans=research
    print("Loaded",m.counts,m.audit,"refits",len(folds),"slots",len(trace),flush=True)
    dump(model,dict(columns=FEATURES,folds=folds))
    dump(path/"decisions.json",trace)
    dump(path/"freeze.json",dict(model=digest(model),decisions=digest(path/"decisions.json")))
    result,tables=evaluate(m,research)
    dump(path/"summary.json",result)
    for k,rows in tables.items():
        if rows:
            save(path/(k+".csv"),rows)
    dump(path/"checksums.json",{str(p.relative_to(ROOT)):digest(p) for p in [*path.iterdir(),model]})
    print("Completed",name,result["activation"],result["paired"]["AI-R"])


def verify(name):
    path,model=paths(name)
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    from src.minutes.gate import roll
    from src.minutes import CUT
    from collect import read
    m,r=build()
    folds,trace,plans=r
    assert load(model)["folds"]==folds and load(path/"decisions.json")==trace
    assert all(v["last"]<=m.days.index(day)-3 for day,v in folds.items())
    for s in trace:
        if s["arm"]:
            proposal=plans["AI"][m.days.index(s["day"]),s["slot"]]
            assert proposal["code"]==s["items"][s["arm"]]["code"]
            assert s["estimates"][s["arm"]]["net"]>0
    data,tables=evaluate(m,r)
    assert data==load(path/"summary.json")
    for k,rows in tables.items():
        if rows:
            for row,original in zip(read(path/(k+".csv")),rows,strict=True):
                assert row=={key:("" if v is None else str(v)) for key,v in original.items()}
    for policy in plans:
        cash,qty=1e7,0
        for t in tables["ledger"]:
            if t["model"]!=policy:
                continue
            hh,mm=map(int,t["time"].split(":"))
            slot=(hh-9)*12+mm//5
            i=m.days.index(t["day"])
            n,p=t["qty"],t["price"]
            assert n<=int(.01*m.bar(i,t["code"],slot)[4])
            if t["side"] in ("buy","miss"):
                target=plans[policy][i,slot-1]
                assert qty==0 and target["code"]==t["code"] and n*p<=cash*t["weight"]+1e-6
                assert not n or 0<p<=1.02*target["price"]
                cash-=n*p*1.0005
                qty+=n
                code=t["code"]
                opened=(i,slot)
            else:
                assert code==t["code"] and (i,slot)>opened
                cash+=n*p*.9975
                qty-=n
            assert qty==t["remaining"] and qty>=0 and abs(cash-t["cash"])<.001
        if not qty:
            assert abs(100*(cash/1e7-1)-data["results"][policy]["account"]["net"])<1e-7
    print("PASS hashes, retraining, 5m orders, ledger arithmetic, identical summaries",flush=True)
    for day,slot in ((m.days[-1],57),("20261120",27),(CUT,12)):
        i=m.days.index(day)
        for n,bars in m.bars.items():
            bars[i,:,slot*5//n:,:]=0
            bars[i+1:]=0
        partial=roll(m,until=(i,slot))
        assert partial[0]=={d:v for d,v in folds.items() if d<=day}
        assert partial[1]==[v for v in trace if (v["day"],v["slot"])<=(day,slot)]
        print("PASS future deletion",day,slot,len(partial[1]),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    {"run":run,"verify":verify}[sys.argv[1]](sys.argv[2])
