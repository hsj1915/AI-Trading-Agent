"""A07 | supervisor decides only whether to pass through a frozen quant signal."""
import datetime as dt
from dataclasses import dataclass
from enum import Enum
import json
import math
import numpy as np

from ownership import owned
from collect import digest, KST
from collect_context import FOLDER, MANIFEST
from src.regime import market_state, label, COLUMNS
from src.offense import leaders
from src.strategies import candidates
from src.training import fit, predict

SLEEVES = ("Q","GAP")
EXTRA = ["k200_hour","k150_hour","k150_minus_k200_5d","k200_dd252",
         "sp500_prior","soxx_prior","vix_percentile","prior20_mean","prior20_p10"]
NAMES = COLUMNS+EXTRA


class Action(Enum):
    RUN = "RUN"
    PAUSE = "PAUSE"


@dataclass(frozen=True)
class Signal:
    code: str
    price: float


def admit(signal, action):
    """Untrusted fields, commands and scores cannot affect prices or sizing."""
    return signal if type(signal) is Signal and action is Action.RUN else None


def decide(model, features):
    if features is None or model is None:
        return Action.PAUSE
    try:
        if len(features)!=len(model["w"]) or not np.isfinite(features).all():
            return Action.PAUSE
        score=predict(model,features)
    except (ValueError,KeyError,TypeError,ArithmeticError):
        return Action.PAUSE
    return Action.RUN if math.isfinite(score) and score>0 else Action.PAUSE


def read_sources():
    manifest=json.loads(owned(MANIFEST).read_bytes())
    data={}
    for key,r in manifest.items():
        p=owned(FOLDER/(key+".json"),FOLDER)
        if digest(p)!=r["hash"]:
            raise ValueError(key)
        chart=json.loads(p.read_bytes())["chart"]["result"][0]
        quote=chart["indicators"]["quote"][0]
        rows=data[key]={}
        for j,epoch in enumerate(chart["timestamp"]):
            # For these feeds, the UTC/Seoul series date equals the exchange session date.
            tz=KST if key.startswith("k") else dt.timezone.utc
            stamp=dt.datetime.fromtimestamp(epoch,tz)
            day=stamp.strftime("%Y%m%d")
            c=quote["close"][j]
            if not c or not math.isfinite(c) or c<=0:
                continue
            if key.endswith("_1h"):
                o=quote["open"][j]
                if stamp.hour!=10 or stamp.minute or not o or o<=0 or not quote["volume"][j]:
                    continue
                rows[day]=c/o-1
            else:
                rows[day]=float(c)
    return data


def external(data,day):
    # Always take the prior session, even when a vendor timestamps a daily bar at the open.
    values={}
    last={}
    date=dt.datetime.strptime(day,"%Y%m%d")
    for key,n in (("k200",252),("k150",6),("sp500",2),("chips",2),("vix",252)):
        ds=data[key+"_1d"]
        dates=sorted(d for d in ds if d<day)[-n:]
        if len(dates)<n or (date-dt.datetime.strptime(dates[-1],"%Y%m%d")).days>7:
            return None,{}
        values[key]=[ds[d] for d in dates]
        last[key]=dates[-1]
    if not all(day in data[k+"_1h"] for k in ("k200","k150")):
        return None,{}
    def ret(k,n):
        return values[k][-1]/values[k][-1-n]-1
    k=values["k200"]
    v=values["vix"]
    return [data["k200_1h"][day],data["k150_1h"][day],ret("k150",5)-ret("k200",5),
            k[-1]/max(k)-1,ret("sp500",1),ret("chips",1),
            sum(z<=v[-1] for z in v)/len(v)],last


def roll(m,sources,until=None):
    start=m.days.index("20260102")
    history={k:[] for k in SLEEVES}
    closed={k:[] for k in SLEEVES}
    cache,books,folds,decisions={},{},{},[]
    for i in range(20,len(m.days) if until is None else until+1):
        # Historical outcomes are simulated for the original rule including paused dates.
        j=i-2
        if j in cache:
            for k,(sig,x) in cache[j].items():
                if not sig:
                    continue
                y=label(m,j,sig.code,sig.price)
                if y is not None:
                    closed[k].append((j+1,y))
                    if x is not None:
                        history[k].append((j,x,y))
        day=m.days[i]
        book,state=m.snapshot(i)
        base=market_state(m,i,state)
        extra,dates=external(sources,day)
        ranks=candidates(book)
        picks={"Q":next(iter(ranks["sector"] or ranks["momentum"]),""),
               "GAP":leaders(m,i,book)["GAP"]}
        books[i]={c:{"p":book[c]["p"]} for c in set(picks.values()) if c}
        if i>=start and (i-start)%20==0:
            version=day
            models=folds[day]={}
            for k,rows in history.items():
                models[k]={"compact":fit([(j0,z[:9],y0) for j0,z,y0 in rows],i),
                           "expanded":fit(rows,i)}
                assert all(u["last_label"]<=i-3 for u in models[k].values())
        cache[i]={}
        row=dict(day=day,prior_sessions=dates)
        for k,c in picks.items():
            sig=Signal(c,book[c]["p"]) if c else None
            prior=closed[k][-20:]
            x=None
            if len(prior)==20 and base is not None and extra is not None:
                pnl=[v for _,v in prior]
                x=base+extra+[float(np.mean(pnl)),float(np.quantile(pnl,.10))]
            cache[i][k]=(sig,x)
            if i<start:
                continue
            assert all(j0<i for j0,_ in prior)
            record=row[k]=dict(code=c,x=x,latest_outcome=m.days[prior[-1][0]] if prior else None)
            for variant,model in models[k].items():
                features=(x[:9] if variant=="compact" else x) if x is not None else None
                action=decide(model,features) if sig else Action.PAUSE
                record[variant]=dict(action=action.value,code=admit(sig,action).code if admit(sig,action) else "",
                                     net_pp=predict(model,features) if features is not None and sig else None)
            record["mean"]=c if x is not None and models[k]["expanded"]["bias"]>0 else ""
        if i>=start:
            decisions.append(dict(**row,model=version))
    return folds,decisions,books
