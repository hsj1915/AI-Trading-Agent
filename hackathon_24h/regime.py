"""A04 evaluation. Offline only; prior agent outputs join after new decisions freeze."""
from actions import paths, load, confirm, source_records
from research import dump, digest, save, KST
from ownership import ROOT, owned
import sys
import datetime

LEGACY = ("D","FT","EV","LTR","raw_strategy","T","F","sector","momentum","cash")


def input_hashes():
    files = source_records()
    old, _ = paths("A03")
    confirm(load(old/"before.json")["files"])
    confirm(load(old/"checksums.json"))
    for file in ("decisions.json","summary.json","checksums.json"):
        files[str((old/file).relative_to(ROOT))] = digest(old/file)
    spec = ROOT/"config/A04.md"
    if digest(spec) != spec.with_suffix(".sha256").read_text().strip().lower():
        raise ValueError("A04 protocol changed")
    files["config/A04.md"] = digest(spec)
    return files


def add_legacy(m, plans, weights):
    from src.regime import CAP
    a,b,c = [load(paths(k)[0]/"decisions.json") for k in ("A01","A02","A03")]
    for i,old,net,action in zip(plans["Q"],a,b,c,strict=True):
        assert m.days[i] == old["day"] == net["day"] == action["day"]
        assert plans["Q"][i] == old["Q"] == net["Q"] == action["Q"]
        for k in LEGACY:
            code = net[k] if k=="FT" else action[k]["code"] if k in ("LTR","EV") else old[k]
            plans[k][i] = code
            weights[k][i] = CAP if code else 0.


def diagnostics(m, replay, cut, end):
    import numpy as np
    from src.regime import POLICIES, ARMS, label
    from src.regime.replay import simulate
    ck, trace, books, plans, weights = replay
    out, errors = [], {a:[] for a in (*ARMS,"spread")}
    for d in trace:
        i = m.days.index(d["day"])
        if i < cut or i >= end:
            continue
        state, pred = d["state"], d["estimates"]
        regime = ("missing" if state is None else "up" if state[0]>.002
                  else "down" if state[0]<-.002 else "neutral")
        y = {}
        for a,c in d["picks"].items():
            if not c or pred is None:
                continue
            v = label(m,i,c,books[i][c]["p"])
            if v is not None:
                y[a] = v
                loss = max(0.,-v)
                errors[a].append([pred["historical"][a]-loss,pred["losses"][a]-loss])
        if len(y)==2:
            diff = y["momentum"]-y["sector"]
            errors["spread"].append([ck[d["model"]]["spread"]["bias"]-diff,pred["spread"]-diff])
        row = dict(day=d["day"], regime=regime, route=d["S"]["strategy"], Q=plans["Q"][i],
                   S=plans["S"][i], different=plans["Q"][i]!=plans["S"][i],
                   SR_weight=weights["SR"][i], R_weight=weights["R"][i])
        for k in POLICIES:
            res = simulate(m,plans[k],books,weights[k],i,i+1)
            row[k+"_pp"] = None if res["residual"] else res["net"]
        out.append(row)
    def gaps(a,b,subset):
        vals = [r[a+"_pp"]-r[b+"_pp"] for r in subset
                if r[a+"_pp"] is not None and r[b+"_pp"] is not None]
        return dict(n=len(vals),wins=sum(x>0 for x in vals),losses=sum(x<0 for x in vals),
                    mean_pp=np.mean(vals) if vals else None)
    changed = [r for r in out if r["different"]]
    details = dict(changed=len(changed),selection=gaps("S","Q",changed),
        sizing=gaps("SR","S",out),risk_only=gaps("R","Q",out),
        rmse={a:dict(n=len(v),mean_vs_model=np.sqrt(np.mean(np.square(v),axis=0)).tolist())
              for a,v in errors.items()},
        regime={g:gaps("SR","Q",[r for r in out if r["regime"]==g])
                for g in ("up","down","neutral")})
    return out,details


def evaluate(m,replay):
    import numpy as np
    from src.regime.replay import simulate
    from src.evaluation import stats, paired
    _, _, books, plans, weights = replay
    add_legacy(m,plans,weights)
    cut,end = m.days.index("20260401"),m.days.index("20261217")
    results, series = {}, {}
    windows, ledger, curves = [], [], []
    for k,plan in plans.items():
        def sim(i,j,**kw):
            return simulate(m,plan,books,weights[k],i,j,**kw)
        log,curve = [],[]
        account = sim(cut,end,log=log,curve=curve)
        ledger.extend(dict(model=k,**v) for v in log)
        curves.extend(dict(model=k,**v) for v in curve)
        summary = results[k] = dict(account=account,diagnostic=sim(cut,end,stop=False))
        for n,cost in [(5,0),(9,0),(10,0),(9,.001)]:
            h = str(n) if not cost else "9_stress"
            sample = [sim(i,i+n-1,extra=cost) for i in range(cut,end-n+2)]
            vals = [r["net"] for r in sample]
            windows.extend(dict(model=k,horizon=h,start=m.days[cut+i],**r)
                           for i,r in enumerate(sample))
            summary[h] = dict(**stats(vals),mean_buys=np.mean([r["buys"] for r in sample]),
                              open_windows=sum(r["residual"]>0 for r in sample),
                              nonoverlap=stats(vals[::n]))
            if h=="9":
                series[k]=vals
    prior = load(paths("A03")[0]/"summary.json")["results"]
    for k in ("Q",*LEGACY):
        assert results[k]==prior[k], "Replay drift: "+k
    contrasts = [("SR",k) for k in series if k!="SR"] + [
        ("S","Q"),("R","Q"),("R","R0"),("SR0","S"),("SR0","R0")]
    comparisons = {a+"-"+b:paired(series[a],series[b]) for a,b in contrasts}
    signals,diagnostic = diagnostics(m,replay,cut,end)
    return (dict(days=[m.days[cut],m.days[end]],sessions=end-cut+1,results=results,
                 comparisons=comparisons,diagnostic=diagnostic),
            dict(windows=windows,equity=curves,ledger=ledger,signals=signals))


def run(name):
    path, model = paths(name)
    if path.exists() or model.exists():
        raise FileExistsError("Choose a new run ID")
    inputs = input_hashes()
    from src.market_data import Market
    from src.regime import roll, COLUMNS
    path.mkdir()
    dump(path/"before.json",dict(time=datetime.datetime.now(KST).isoformat(),files=inputs))
    m = Market()
    replay = roll(m)
    folds, trace = replay[:2]
    dump(model,dict(columns=COLUMNS,folds=folds))
    dump(path/"decisions.json",trace)
    dump(path/"freeze.json",dict(decisions=digest(path/"decisions.json"),model=digest(model)))
    summary, tables = evaluate(m,replay)
    dump(path/"summary.json",summary)
    for table,rows in tables.items():
        save(path/(table+".csv"),rows)
    dump(path/"checksums.json",{str(p.relative_to(ROOT)):digest(p) for p in [*path.iterdir(),model]})
    print("Completed",name,len(folds),"fits per target",len(trace),"dates; Q and legacy paths matched")


def verify(name):
    path,model = paths(name)
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    from src.market_data import Market
    from src.regime import roll, ARMS, POLICIES
    from src.risk import size
    from collect import read
    m = Market()
    replay = roll(m)
    folds, trace, books, plans, weights = replay
    assert folds == load(model)["folds"] and trace == load(path/"decisions.json")
    for d in trace:
        i = m.days.index(d["day"])
        assert all(f["last_label"]<=i-3 for f in folds[d["model"]].values())
        for policy in POLICIES:
            pick = d[policy]
            if pick["code"]:
                assert pick["strategy"] in ARMS
                assert pick["code"]==d["picks"][pick["strategy"]]
                assert 0 < pick["weight"] <= .45
            else:
                assert pick["strategy"]=="cash" and pick["weight"]==0
    summary,tables = evaluate(m,replay)
    assert summary==load(path/"summary.json")
    for table,rows in tables.items():
        stored = read(path/(table+".csv"))
        for r,original in zip(stored,rows,strict=True):
            assert r=={k:("" if v is None else str(v)) for k,v in original.items()}
    for k in POLICIES:
        cash, qty = 1e7,0
        for row in tables["ledger"]:
            if row["model"]!=k:
                continue
            j = m.days.index(row["day"])
            n,p,c = row["qty"],row["px"],row["code"]
            if row["side"] in ("buy","unfilled"):
                assert not qty and c==plans[k][j] and row["hour"]==12
                limit,_ = size(cash,books[j][c]["p"])
                assert n*limit <= cash*weights[k][j]+1e-7 and (not n or p<=limit)
                cash -= n*p*1.0005
                qty += n
                held = c
            else:
                assert c==held and row["hour"] in (11,14)
                cash += n*p*.9975
                qty -= n
            assert qty==row["remaining"] and qty>=0 and abs(cash-row["cash"])<.001
    print("PASS hashes, all paths, quantities, fixed picks and cash",flush=True)
    for day in ("20261126","20260409"):
        for daily in [*m.daily.values(),m.bench]:
            for k in list(daily):
                if k>=day:
                    del daily[k]
        for bars in m.hourly.values():
            for key in list(bars):
                if key>(day,10):
                    del bars[key]
        ck, partial = roll(m,until=m.days.index(day))[:2]
        assert ck=={d:v for d,v in folds.items() if d<=day}
        assert partial==[d for d in trace if d["day"]<=day]
        print("PASS future deletion",day,len(partial),"decisions",flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    {"run":run,"verify":verify}[sys.argv[1]](sys.argv[2])
