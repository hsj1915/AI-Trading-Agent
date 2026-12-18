"""Closed-bar market snapshots and fixed intraday signals, KST."""
from collections import Counter
import datetime as dt
import json
import math
import numpy as np
from collect import KST, read, digest, U
from collect_minutes import DATA, MANIFEST
from ownership import owned

ARMS = ("B5","M15","V15")
SLOTS = (12,27,42,57)
FEATURES = ("median_15","median_60","up_fraction","dispersion","log_rel_vol")
START = "20260922"
CUT = "20261102"
LAST = "20261217"


def clock(slot):
    return f"{9+slot//12:02d}:{(slot%12)*5:02d}"


class Minutes:
    def __init__(self, market):
        meta=json.loads(owned(MANIFEST).read_bytes())
        if meta["universe"]!=digest(U):
            raise ValueError("Universe changed")
        self.market=market
        self.days=[d for d in market.days if START<=d<=LAST]
        self.codes=[r["code"] for r in read(U) if r["status"]=="ok"]
        self.ix={c:j for j,c in enumerate(self.codes)}
        dates={d:i for i,d in enumerate(self.days)}
        self.bars={n:np.zeros((len(dates),len(self.codes),360//n,5)) for n in (5,15)}
        self.counts=Counter()
        for r in meta["files"]:
            if "error" in r:
                continue
            p=owned(DATA/r["file"],DATA)
            if digest(p)!=r["hash"]:
                raise ValueError("Changed source "+p.name)
            s=json.loads(p.read_bytes())["chart"]["result"][0]
            assert s["meta"]["symbol"]==r["symbol"] and s["meta"]["dataGranularity"]==r["interval"]
            n=int(r["interval"][:-1])
            j=self.ix[r["symbol"][:6]]
            q=s["indicators"]["quote"][0]
            values=list(zip(*(q[k] for k in ("open","high","low","close","volume")),strict=True))
            for epoch,b in zip(s["timestamp"],values,strict=True):
                t=dt.datetime.fromtimestamp(epoch,KST)
                i=dates.get(t.strftime("%Y%m%d"))
                minute=(t.hour-9)*60+t.minute
                if i is None or not 0<=minute<360 or minute%n or t.second:
                    continue
                if any(x is None or not math.isfinite(x) for x in b):
                    continue
                o,h,l,c,v=b
                if not (0<l<=min(o,c)<=max(o,c)<=h and v>=0):
                    continue
                bar=self.bars[n][i,j,minute//n]
                if bar[0]:
                    raise ValueError("Duplicated bar")
                bar[:]=b
                self.counts[str(n)]+=1
        self.audit=Counter()
        self.eligible={}
        for i,d in enumerate(self.days):
            idx=market.days.index(d)
            prior=market.days[idx-20:idx]
            liquid=[]
            for c in self.codes:
                history=market.daily[c]
                if len(prior)!=20 or any(day not in history for day in prior):
                    continue
                adv=sum(history[day][1]*history[day][2] for day in prior)/20
                if adv>=3e9:
                    liquid.append((adv,c))
            self.eligible[i]=[self.ix[c] for _,c in sorted(liquid,reverse=True)[:150]]

    def bar(self,i,c,slot):
        return self.bars[5][i,self.ix[c],slot]


def candidates(a,b):
    """a and b are arrays of 12x5m and 4x15m bars. Newest bar is complete."""
    price=a[-1,3]
    five=price/a[-1,0]-1
    hour=price/b[0,0]-1
    last15=price/b[-1,0]-1
    first45=b[-2,3]/b[0,0]-1
    rv5=a[-1,4]/max(1.,a[:-1,4].mean())
    rv15=b[-1,4]/max(1.,b[:-1,4].mean())
    previous=a[-7:-1,1].max()
    spread=np.clip(2*(a[:,1]-a[:,2]).mean()/price,.006,.025)
    scores={}
    if price>previous and five>0 and rv5>=1:
        scores["B5"]=(price/previous-1)*math.log1p(rv5)
    if hour>0 and last15>0 and rv15>=1:
        scores["M15"]=last15*math.log1p(rv15)
    if first45<0 and last15>0 and five>0:
        scores["V15"]=-first45*last15*math.log1p(rv15)
    return (last15,hour,math.log1p(rv15)),scores,float(spread)


def snapshot(m,i,slot):
    assert slot in SLOTS
    market=[]
    top={}
    for j in m.eligible[i]:
        a=m.bars[5][i,j,slot-12:slot]
        b=m.bars[15][i,j,slot//3-4:slot//3]
        if a[:,0].min()<=0 or b[:,0].min()<=0 or a[-1,4]<=0 or a[:-1,4].sum()<=0:
            m.audit["missing_or_zero"]+=1
            continue
        z=a.reshape(4,3,5)
        joined=np.column_stack((z[:,0,0],z[:,:,1].max(1),z[:,:,2].min(1),z[:,-1,3]))
        if not np.array_equal(joined,b[:,:4]):
            m.audit["price_mismatch"]+=1
            continue
        m.audit["matched"]+=1
        x,score,trail=candidates(a,b)
        market.append(x)
        c=m.codes[j]
        for k,v in score.items():
            if k not in top or (v,c)>top[k][:2]:
                top[k]=(float(v),c,float(a[-1,3]),trail)
    state=None
    items={}
    if len(market)>=60:
        r,h,vol=np.asarray(market).T
        state=list(map(float,[np.median(r),np.median(h),np.mean(r>0),np.std(r),np.median(vol)]))
        items={k:dict(code=c,signal=p,trail=t,score=s) for k,(s,c,p,t) in top.items()}
    return dict(day=m.days[i],slot=slot,time=clock(slot),coverage=len(market),state=state,items=items)
