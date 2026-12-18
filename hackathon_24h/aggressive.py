"""A05. Preselect on Q1, freeze, then replay every prespecified policy."""
from actions import paths, confirm, load
from ownership import ROOT
from research import digest, dump, save, KST
import sys
import datetime


def inputs():
    from regime import input_hashes
    files = input_hashes()
    path,_ = paths("A04")
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    for name in ("decisions.json","summary.json","checksums.json"):
        files[str((path/name).relative_to(ROOT))] = digest(path/name)
    spec = ROOT/"config/A05.md"
    if digest(spec)!=spec.with_suffix(".sha256").read_text().strip().lower():
        raise ValueError("A05 protocol has changed")
    files["config/A05.md"] = digest(spec)
    return files


def simulate_stream(m,books,stream,i,j,**kw):
    from src.offense.replay import simulate
    codes, weights, guard = stream
    return simulate(m,codes,books,weights,i,j,guard=guard,**kw)


def choose(validation):
    eligible = [k for k,v in validation.items() if v["account"]["mdd"] >= -10
                and v["account"]["buys"]>=10]
    return max(eligible,key=lambda k:validation[k]["median"],default=None)


def preselect(m, short):
    from src.offense import streams, RULES
    import numpy as np
    _, decisions, books = short
    options = streams(m,decisions)
    start,end = m.days.index("20260102"),m.days.index("20260401")-1
    assert decisions[-1]["day"]==m.days[end]
    info = {}
    for rule in RULES:
        k = rule+"_AG"
        vals = [simulate_stream(m,books,options[k],i,i+8)["net"] for i in range(start,end-7)]
        info[k] = dict(median=np.median(vals),windows=len(vals),
                       account=simulate_stream(m,books,options[k],start,end))
    return dict(last_day=m.days[end],policies=info,primary=choose(info))


def add_baselines(m, options, trace):
    path,_ = paths("A04")
    previous = load(path/"decisions.json")
    assert [x["day"] for x in previous]==[x["day"] for x in trace]
    for k in ("Q","R0","R","SR"):
        plan = {m.days.index(d["day"]):d[k]["code"] for d in previous}
        weights = {m.days.index(d["day"]):d[k]["weight"] for d in previous}
        options[k] = plan,weights,False
        if k!="SR":
            options[k+"_G"] = plan,weights,True
    older = load(paths("A03")[0]/"decisions.json")
    assert [x["day"] for x in older]==[x["day"] for x in trace]
    ev = {m.days.index(d["day"]):d["EV"]["code"] for d in older}
    options["EV"] = ev,{i:.45 if c else 0. for i,c in ev.items()},False


def report(m,replay,primary):
    from src.offense import streams, RULES
    from src.regime import label
    from src.evaluation import stats, paired
    import numpy as np
    _, trace, books = replay
    options = streams(m,trace)
    add_baselines(m, options,trace)
    start,end = m.days.index("20260401"),m.days.index("20261217")
    results, series, diagnostics = {}, {}, {}
    windows,orders,ledger,curves = [],[],[],[]
    for name,stream in options.items():
        def sim(i,j,**kw):
            return simulate_stream(m,books,stream,i,j,**kw)
        audit,log,curve = [],[],[]
        acct = sim(start,end,log=log,curve=curve,audit=audit)
        orders.extend(dict(model=name,**v) for v in audit)
        ledger.extend(dict(model=name,**v) for v in log)
        curves.extend(dict(model=name,**v) for v in curve)
        summary = results[name] = dict(account=acct,stress_account=sim(start,end,extra=.001),
            guard_cuts=sum(v["target"]+1e-10<v["initial"] for v in audit),
            zero_qty=sum(v["requested"]==0 for v in audit),
            active_days=sum(bool(stream[0][j]) for j in range(start,end)),
            avg_requested=np.mean([v["initial"] for v in audit]) if audit else None,
            avg_target=np.mean([v["target"] for v in audit]) if audit else None)
        for n,extra in ((5,0),(9,0),(10,0),(9,.001)):
            horizon = "9_stress" if extra else str(n)
            sample = [sim(i,i+n-1,extra=extra) for i in range(start,end-n+2)]
            vals = [r["net"] for r in sample]
            windows.extend(dict(model=name,horizon=horizon,start=m.days[start+j],**row)
                           for j,row in enumerate(sample))
            summary[horizon] = dict(**stats(vals),mean_buys=np.mean([r["buys"] for r in sample]),
                open_windows=sum(r["residual"]>0 for r in sample), nonoverlap=stats(vals[::n]))
            if horizon=="9":
                series[name] = vals
    old = load(paths("A04")[0]/"summary.json")["results"]
    for k in ("Q","R0","R","SR","EV"):
        for h in ("account","5","9","10","9_stress"):
            assert old[k][h]==results[k][h],(k,h)
    contrasts = {}
    for k in RULES:
        for a,others in [("AG",["FG","HG","A","Q","R","R_G","EV"]),
                         ("A",["F","H","R"]),("F",["Q"]),("FG",["Q_G"])]:
            left = k+"_"+a
            for b in others:
                right = k+"_"+b if b in ("F","FG","HG","H","A") else b
                contrasts[left+"-"+right] = paired(series[left],series[right])
        errs = []
        market = {"up":[],"down":[],"neutral":[]}
        for row in trace:
            i = m.days.index(row["day"])
            d = row[k]
            c = d["code"]
            if not (start<=i<end and c and d["loss"] is not None):
                continue
            val = label(m,i,c,books[i][c]["p"])
            if val is None:
                continue
            loss = max(0.,-val)
            errs.append([d["historical"]-loss,d["loss"]-loss])
            group = "up" if row["state"][0]>.002 else "down" if row["state"][0]<-.002 else "neutral"
            one = simulate_stream(m,books,options[k+"_A"],i,i+1)
            if not one["residual"]:
                market[group].append(one["net"])
        diagnostics[k] = dict(n=len(errs),
            mean_vs_ai_rmse=np.sqrt(np.mean(np.square(errs),axis=0)).tolist() if errs else None,
            market={k:stats(v) if v else None for k,v in market.items()})
    out = dict(primary=primary, dates=[m.days[start],m.days[end]],sessions=end-start+1,
               results=results,comparisons=contrasts,diagnostic=diagnostics)
    return out,dict(windows=windows,orders=orders,ledger=ledger,equity=curves)


def run(name):
    path,model = paths(name)
    if path.exists() or model.exists():
        raise FileExistsError("Use a fresh ID")
    frozen = inputs()
    from src.market_data import Market
    from src.regime import COLUMNS
    from src.offense import roll
    path.mkdir()
    dump(path/"before.json",dict(time=datetime.datetime.now(KST).isoformat(),files=frozen))
    m = Market()
    short = roll(m,until=m.days.index("20260401")-1)
    selection = preselect(m,short)
    dump(path/"selection.json",selection)
    print("Q1 selection frozen:",selection["primary"],flush=True)
    replay = roll(m)
    ck,trace = replay[:2]
    assert short[1]==trace[:len(short[1])]
    dump(model,dict(columns=COLUMNS,folds=ck))
    dump(path/"decisions.json",trace)
    dump(path/"freeze.json",dict(decisions=digest(path/"decisions.json"),
         selection=digest(path/"selection.json"), model=digest(model)))
    result,tables = report(m,replay,selection["primary"])
    dump(path/"summary.json",result)
    for k,rows in tables.items():
        save(path/(k+".csv"),rows)
    dump(path/"checksums.json",{str(p.relative_to(ROOT)):digest(p) for p in [*path.iterdir(),model]})
    print("Complete",name,len(ck),"fit dates",len(trace),"decision dates;",len(result["results"]),"paths")


def verify(name):
    path,model=paths(name)
    confirm(load(path/"checksums.json"))
    confirm(load(path/"before.json")["files"])
    from src.market_data import Market
    from src.offense import roll, RULES
    from src.risk import size
    from collect import read
    m=Market()
    replay=roll(m)
    ck,trace,books=replay
    assert ck==load(model)["folds"] and trace==load(path/"decisions.json")
    for day,models in ck.items():
        assert all(x is None or x["last_label"]<=m.days.index(day)-3 for x in models.values())
    selection=load(path/"selection.json")
    result,tables=report(m,replay,selection["primary"])
    assert result==load(path/"summary.json")
    for k,rows in tables.items():
        for r,v in zip(read(path/(k+".csv")),rows,strict=True):
            assert r=={key:("" if val is None else str(val)) for key,val in v.items()}
    by_day={d["day"]:d for d in trace}
    for u in tables["orders"]:
        k,_,mode=u["model"].partition("_")
        if k not in RULES:
            continue
        ref=by_day[u["day"]][k]
        assert u["code"]==ref["code"] and u["initial"]==ref[mode[0]]
        assert 0 < u["target"] <= u["initial"] <= .45
        cap,_=size(u["cash"],books[m.days.index(u["day"])][u["code"]]["p"])
        assert u["filled"]<=u["requested"] and u["requested"]*cap<=u["cash"]*u["target"]+1e-6
        if mode.endswith("G"):
            assert u["requested"]*cap*.20<=.90*(u["cash"]-.90*u["peak"])+1e-6
    for k in result["results"]:
        cash,qty=1e7,0
        for t in tables["ledger"]:
            if t["model"]!=k:
                continue
            n,p=t["qty"],t["px"]
            if t["side"] in ("buy","unfilled"):
                assert qty==0 and t["hour"]==12
                cash-=n*p*1.0005
                qty+=n
                held=t["code"]
            else:
                assert t["hour"] in (11,14) and t["code"]==held
                cash+=n*p*.9975
                qty-=n
            assert qty==t["remaining"] and qty>=0 and abs(cash-t["cash"])<.001
    print("PASS hashes, weights, plans, accounts, all tables and baseline checks", flush=True)
    for day in ("20261126","20260409","20260401"):
        for daily in [*m.daily.values(),m.bench]:
            for k in list(daily):
                if k>=day:
                    del daily[k]
        for bars in m.hourly.values():
            for key in list(bars):
                if key>(day,10):
                    del bars[key]
        partial=roll(m,until=m.days.index(day))
        assert partial[0]=={k:v for k,v in ck.items() if k<=day}
        assert partial[1]==[x for x in trace if x["day"]<=day]
        print("PASS future deletion",day,len(partial[1]),flush=True)
    # Confirm that selecting on Q1 is invariant to all future outcomes.
    start=m.days.index("20260401")
    assert preselect(m,roll(m,until=start-1))==selection
    print("PASS Q1 selection")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Audit assertions required")
    {"run":run,"verify":verify}[sys.argv[1]](sys.argv[2])
