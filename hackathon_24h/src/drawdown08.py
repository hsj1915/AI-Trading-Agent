"""Audit the fixed fill path at hourly extremes, never feed future prices to the strategy."""
import datetime as dt
import math
from actions import load
from collect import RAW,KST
from collections import defaultdict

class HourlyRisk:
    def __init__(self,m):
        self.m=m
        self.bars={}

    def bars_for(self,c):
        if c not in self.bars:
            symbol=self.m.rows[c]['symbol']
            data=load(RAW/(symbol+'_1h.json'))['chart']['result'][0]
            quotes=data['indicators']['quote'][0]
            bars=self.bars[c]={}
            for j,ts in enumerate(data['timestamp']):
                stamp=dt.datetime.fromtimestamp(ts,KST)
                if stamp.minute:continue
                v=[quotes[k][j] for k in ('open','high','low','close')]
                if all(p and p>0 and math.isfinite(p) for p in v) and min(v)==v[2] and max(v)==v[1]:
                    bars[stamp.strftime('%Y%m%d'),stamp.hour]=v
        return self.bars[c]

    def audit(self,log,days):
        grouped=defaultdict(list)
        for row in log:grouped[row['day'],row['hour']].append(row)
        peak=cash=1e7
        q=missing=0
        held=''
        lower=upper=0.
        def mark(p):
            nonlocal peak,lower,upper
            nav=cash+q*p*.9975
            peak=max(nav,peak)
            lower=max(lower,1-nav/peak)
            upper=max(upper,lower)
        for d in days:
            for h in range(9,16):
                for r in grouped[d,h]:
                    if r['px']>0:mark(r['px'])
                    assert not q or held==r['code']
                    q,cash,held=r['remaining'],r['cash'],r['code']
                    if r['px']>0:mark(r['px'])
                if q:
                    bar=self.bars_for(held).get((d,h))
                    if bar is None:
                        missing+=1
                        continue
                    op,hi,lo,cl=bar
                    mark(op)
                    upper=max(upper,1-(cash+q*lo*.9975)/max(peak,cash+q*hi*.9975))
                    mark(lo)
                    mark(hi)
                    mark(cl)
            if q:
                p=self.m.daily[held].get(d,(0,0,0))[1]
                if p>0:mark(p)
        return dict(low_first=100*lower,high_first=100*upper,unpriced_hours=missing)
