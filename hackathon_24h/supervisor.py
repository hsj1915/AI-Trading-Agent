"""A07 offline evaluation: no brokerage credentials or order APIs."""
import datetime
import sys
from actions import paths,load,confirm
from research import dump,save,digest,KST
from ownership import ROOT
from collect_context import MANIFEST


def inputs():
    from aggressive import inputs as earlier
    files=earlier()
    p,_=paths("A05")
    confirm(load(p/"checksums.json"))
    confirm(load(p/"before.json")["files"])
    spec=ROOT/"config/A07.md"
    if digest(spec)!=spec.with_suffix(".sha256").read_text().strip().lower():
        raise ValueError("A07 protocol changed")
    for f in (MANIFEST,spec,p/"summary.json"):
        files[str(f.relative_to(ROOT))]=digest(f)
    return files


def streams(m,trace):
    from src.supervisor import SLEEVES
    old=load(paths("A04")[0]/"decisions.json")
    plans={}
    for sleeve in SLEEVES:
        for variant in ("always","mean","compact","expanded"):
            codes,weights={},{}
            for d in trace:
                i=m.days.index(d["day"])
                z=d[sleeve]
                c=z["code"] if variant=="always" else z["mean"] if variant=="mean" else z[variant]["code"]
                assert not c or c==z["code"]
                codes[i]=c
                weights[i]=.45
            plans[sleeve+"_"+variant]=(codes,weights,True)
    for policy in ("Q","R0","R"):
        codes,weights={},{}
        for d,prior in zip(trace,old,strict=True):
            i=m.days.index(d["day"])
            assert prior["day"]==d["day"] and prior[policy]["code"]==d["Q"]["code"]
            codes[i]=d["Q"]["code"]
            weights[i]=prior[policy]["weight"]
        plans[policy if policy=="Q" else policy+"_G"]=(codes,weights,policy!="Q")
    plans["Q_expanded_R0"]=(plans["Q_expanded"][0],plans["R0_G"][1],True)
    return plans


def attribution(m,books,plans,trace,cut,end):
    from src.supervisor import SLEEVES
    from src.regime import label
    from src.evaluation import stats
    from src.offense.replay import simulate
    import numpy as np
    signal_rows=[]
    out={}
    for sleeve in SLEEVES:
        errs=[]
        enabled=[]
        opp=[]
        for d in trace:
            i=m.days.index(d["day"])
            if not cut<=i<end:
                continue
            r=d[sleeve]
            c=r["code"]
            if not c:
                continue
            opp.append(i)
            allow=r["expanded"]["action"]=="RUN"
            if allow:
                enabled.append(i)
            y=label(m,i,c,books[i][c]["p"])
            signal_rows.append(dict(sleeve=sleeve,day=d["day"],code=c,action=r["expanded"]["action"],
                                    net_if_allowed=y,forecast=r["expanded"]["net_pp"]))
            if y is not None and r["expanded"]["net_pp"] is not None:
                errs.append([y-r[k]["net_pp"] for k in ("compact","expanded")])
        def describe(action):
            subset=[v["net_if_allowed"] for v in signal_rows if v["sleeve"]==sleeve
                    and v["action"]==action and v["net_if_allowed"] is not None]
            return stats(subset) if subset else None
        rng=np.random.default_rng(1915)
        random=[]
        original,w,_=plans[sleeve+"_always"]
        for _ in range(200):
            perm={j:original[j] for j in rng.choice(opp,size=len(enabled),replace=False)}
            random.append(simulate(m,perm,books,w,cut,end,guard=True)["net"])
        out[sleeve]=dict(opportunities=len(opp),enabled=len(enabled),
                         run=describe("RUN"),pause=describe("PAUSE"),
                         compact_expanded_rmse=np.sqrt(np.mean(np.square(errs),axis=0)).tolist(),
                         random_permission_net=stats(random))
    return out,signal_rows


def compare(m,r):
    import numpy as np
    from src.evaluation import paired,stats
    from src.offense.replay import simulate
    _,trace,books=r
    plans=streams(m,trace)
    cut=m.days.index("20260401")
    end=m.days.index("20261217")
    recent=m.days.index("20261102")
    results,series={},{}
    windows,ledger,curves=[],[],[]
    for name,(plan,weights,guard) in plans.items():
        def sim(i,j,**kw):
            return simulate(m,plan,books,weights,i,j,guard=guard,**kw)
        log,eq=[],[]
        acct=sim(cut,end,log=log,curve=eq)
        ledger.extend(dict(model=name,**v) for v in log)
        curves.extend(dict(model=name,**v) for v in eq)
        record=results[name]=dict(account=acct,recent_account=sim(recent,end),
            stress=sim(cut,end,extra=.001),recent9=stats([sim(i,i+8)["net"] for i in range(recent,end-7)]))
        for n,cost in ((5,0),(9,0),(10,0),(9,.001)):
            tag="9_stress" if cost else str(n)
            rows=[sim(i,i+n-1,extra=cost) for i in range(cut,end-n+2)]
            vals=[u["net"] for u in rows]
            record[tag]=dict(**stats(vals),nonoverlap=stats(vals[::n]),mean_buys=np.mean([x["buys"] for x in rows]),
                             open_windows=sum(x["residual"]>0 for x in rows))
            windows.extend(dict(model=name,horizon=tag,start=m.days[cut+j],**x) for j,x in enumerate(rows))
            if tag=="9":
                series[name]=vals
    legacy=load(paths("A05")[0]/"summary.json")["results"]
    for k,old in [("Q","Q"),("R_G","R_G"),("R0_G","R0_G"),("Q_always","Q_G"),("GAP_always","GAP_FG")]:
        for key in ("account","9","5","10","9_stress"):
            assert results[k][key]==legacy[old][key],(k,key)
    pairs=[(a+"_expanded",a+"_"+b) for a in ("Q","GAP") for b in ("always","mean","compact")]
    pairs.extend([("Q_expanded_R0","R0_G"),("Q_expanded","R_G"),("Q_expanded","Q")])
    comparisons={a+"-"+b:paired(series[a],series[b]) for a,b in pairs}
    diag,signals=attribution(m,books,plans,trace,cut,end)
    return dict(days=[m.days[cut],m.days[end]],results=results,paired=comparisons,diagnostics=diag),dict(
        ledger=ledger,windows=windows,equity=curves,signals=signals)


def run(name):
    path,model=paths(name)
    if path.exists() or model.exists():
        raise FileExistsError(name)
    frozen=inputs()
    from src.market_data import Market
    from src.supervisor import read_sources,roll,NAMES
    path.mkdir()
    dump(path/"before.json",dict(time=datetime.datetime.now(KST).isoformat(),files=frozen))
    m=Market()
    replay=roll(m,read_sources())
    ck,trace,_=replay
    dump(model,dict(columns=NAMES,folds=ck))
    dump(path/"decisions.json",trace)
    dump(path/"freeze.json",dict(model=digest(model),decisions=digest(path/"decisions.json")))
    result,tables=compare(m,replay)
    dump(path/"summary.json",result)
    for key,rows in tables.items():
        save(path/(key+".csv"),rows)
    dump(path/"checksums.json",{str(f.relative_to(ROOT)):digest(f) for f in [model,*path.iterdir()]})
    print("Completed",name,len(ck),"refits",len(trace),"daily decisions; 5 control paths matched")


def verify(name):
    path,model=paths(name)
    confirm(load(path/"checksums.json"))
    confirm(load(path/"before.json")["files"])
    from src.market_data import Market
    from src.supervisor import read_sources,roll,SLEEVES
    from collect import read
    m=Market()
    context=read_sources()
    replay=roll(m,context)
    folds,trace,books=replay
    assert load(model)["folds"]==folds and load(path/"decisions.json")==trace
    result,tables=compare(m,replay)
    assert result==load(path/"summary.json")
    for key,rows in tables.items():
        for row,expected in zip(read(path/(key+".csv")),rows,strict=True):
            assert row=={k:("" if v is None else str(v)) for k,v in expected.items()}
    for d in trace:
        assert all(day<d["day"] for day in d["prior_sessions"].values())
        for sleeve in SLEEVES:
            r=d[sleeve]
            assert not r["latest_outcome"] or r["latest_outcome"]<d["day"]
            for variant in ("compact","expanded"):
                assert r[variant]["code"]==(r["code"] if r[variant]["action"]=="RUN" else "")
    plans=streams(m,trace)
    for key,(codes,weights,guard) in plans.items():
        cash,qty=1e7,0
        for row in tables["ledger"]:
            if row["model"]!=key:
                continue
            n,p=row["qty"],row["px"]
            if row["side"] in ("buy","unfilled"):
                j=m.days.index(row["day"])
                assert qty==0 and row["hour"]==12 and row["code"]==codes[j]
                assert n*p<=cash*weights[j]+1e-6
                cash-=n*p*1.0005
                qty+=n
                held=row["code"]
            else:
                assert row["hour"] in (11,14) and row["code"]==held
                cash+=n*p*.9975
                qty-=n
            assert qty==row["remaining"] and qty>=0 and abs(row["cash"]-cash)<.001
    print("PASS fit, permission, control, ledger and exposure checks",flush=True)
    for day in ("20261126","20260409","20260102"):
        for daily in [*m.daily.values(),m.bench]:
            for k in list(daily):
                if k>=day:
                    del daily[k]
        for hourly in m.hourly.values():
            for k in list(hourly):
                if k>(day,10):
                    del hourly[k]
        for key,rows in context.items():
            for k in list(rows):
                if k>day or (key.endswith("_1d") and k==day):
                    del rows[k]
        ck,partial,_=roll(m,context,m.days.index(day))
        assert ck=={k:v for k,v in folds.items() if k<=day}
        assert partial==[t for t in trace if t["day"]<=day]
        print("PASS future deletion",day,len(partial),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    {"run":run,"verify":verify}[sys.argv[1]](sys.argv[2])
