"""A05 post-hoc liquidity sensitivity. Hold decisions fixed and delay affected exits only."""
from actions import confirm, paths, load
from research import dump, digest, KST
import sys
from pathlib import Path
import datetime as dt


class ExitStress:
    def __init__(self, m):
        from collect import RAW
        self.source = m
        self.days, self.daily = m.days, m.daily
        self.blocked = set()
        for code in m.hourly:
            src=RAW/(m.rows[code]["symbol"]+"_1h.json")
            chart=load(src)["chart"]["result"][0]
            quote=chart["indicators"]["quote"][0]
            for j,t in enumerate(chart["timestamp"]):
                stamp=dt.datetime.fromtimestamp(t,KST)
                if stamp.hour not in (11,14) or stamp.minute:
                    continue
                price=quote["open"][j]
                if not price or any(quote[k][j]!=price for k in ("close","low","high")):
                    continue
                day=stamp.strftime("%Y%m%d")
                if day not in self.days:
                    continue
                i=self.days.index(day)
                if i and price<=.72*self.daily[code].get(self.days[i-1],(0,0,0))[1]:
                    self.blocked.add((i,code,stamp.hour))

    def bar(self,i,code,hour):
        op,close,volume=self.source.bar(i,code,hour)
        return op,close,0 if (i,code,hour) in self.blocked else volume


def run(source,outname):
    path,_=paths(source)
    out,_=paths(outname)
    if out.exists():
        raise FileExistsError(out)
    confirm(load(path/"before.json")["files"])
    confirm(load(path/"checksums.json"))
    from src.market_data import Market
    from src.offense import roll,streams
    from src.evaluation import stats,paired
    from aggressive import simulate_stream,add_baselines
    from collect import read
    m=Market()
    _,trace,books=roll(m)
    assert trace==load(path/"decisions.json")
    options=streams(m,trace)
    add_baselines(m,options,trace)
    stress=ExitStress(m)
    start,end=m.days.index("20260401"),m.days.index("20261217")
    results={}
    for name,stream in options.items():
        log=[]
        account=simulate_stream(stress,books,stream,start,end,log=log)
        affected=[r for r in log if r["side"]=="pending" and
                  (m.days.index(r["day"]),r["code"],r["hour"]) in stress.blocked]
        vals=[simulate_stream(stress,books,stream,j,j+8)["net"] for j in range(start,end-7)]
        results[name]=dict(account=account,blocked_exits=affected,rolling9=stats(vals))
    windows=read(path/"windows.csv")
    def sample(k):
        return [float(r["net"]) for r in windows if r["model"]==k and r["horizon"]=="9"]
    comparison=paired(sample("R_G"),sample("R0_G"))
    out.mkdir()
    dump(out/"summary.json",dict(source=source,source_hash=digest(path/"checksums.json"),
        code=digest(Path(__file__)),results=results,base_R_G_minus_R0_G=comparison))
    print("R_G vs R0_G, base:",comparison)
    for k,d in results.items():
        if d["blocked_exits"] or k in ("R_G","R0_G","BREAK_AG","GAP_AG","REBOUND_AG","PULL_AG"):
            print(k,len(d["blocked_exits"]),d["account"]["net"],d["account"]["mdd"],d["rolling9"]["median"])


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2])

