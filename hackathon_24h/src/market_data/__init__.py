from collections import Counter,defaultdict
import json, datetime as dt, statistics as st, math
import numpy as np
from collect import ROOT, INDEX, RAW, U, read, digest, KST

def parse(symbol,period):
    series=json.loads((RAW/(symbol+'_'+period+'.json')).read_bytes())['chart']['result'][0]
    quotes=series['indicators']['quote'][0]
    out={}
    for i,t in enumerate(series['timestamp']):
        stamp=dt.datetime.fromtimestamp(t,KST)
        date=stamp.strftime('%Y%m%d')
        if date>'20261217' or stamp.minute:continue
        # Reject missing and invalid bars at the time of use.
        vals=tuple(float(quotes[k][i] or 0) for k in ('open','close','volume'))
        if all(math.isfinite(v) and v>0 for v in vals):
            out[date if period=='1d' else (date,stamp.hour)]=vals
    return out

class Market:
    def __init__(self):
        hashes=json.loads((INDEX/'intraday_hashes.json').read_text())
        for f,h in hashes.items():
            p=(INDEX if f in (U.name,'sources.jsonl') else RAW)/f
            if digest(p)!=h:raise ValueError('data changed: '+f)
        self.bench=parse('069500.KS','1d')
        self.days=sorted(self.bench)
        self.rows={r['code']:r for r in read(U)}
        self.daily={};self.hourly={}
        for c,r in self.rows.items():
            if r['status']=='ok':
                self.daily[c]=parse(r['symbol'],'1d')
                self.hourly[c]=parse(r['symbol'],'1h')
        self.audit=Counter()
    def bar(self,i,c,h):
        return self.hourly[c].get((self.days[i],h),(0,0,0))
    def snapshot(self,i):
        # Only the completed 10:00-10:59 bar and prior sessions are accessible here.
        if i<20: return {},None
        prior=self.days[i-20:i]; eligible=[]
        for c,ds in self.daily.items():
            b=self.rows[c]['band']
            self.audit[b,'available']+=1
            if not all(day in ds for day in prior):continue
            hist=[ds[d] for d in prior]
            adv=sum(z*v for _,z,v in hist)/20
            if adv>=3e9:
                self.audit[b,'liquid']+=1
                eligible.append((adv,c,[x[1] for x in hist]))
        book={}
        for _,c,z in sorted(eligible,reverse=True)[:150]:
            a,p,v=self.bar(i,c,10)
            volume=[self.hourly[c][d,10][2] for d in prior if (d,10) in self.hourly[c]]
            if not a or len(volume)<15 or abs(p/z[-1]-1)>.305 or abs(p/a-1)>.3:continue
            returns=np.diff(z[-11:])/np.array(z[-11:-1])
            if max(abs(returns))>.305:continue
            self.audit[self.rows[c]['band'],'selected']+=1
            book[c]=dict(g=self.rows[c]['sector'],p=p,r=p/a-1,amt=p*v,
                         r5=z[-1]/z[-6]-1,rv=v/(sum(volume)/len(volume)),
                         vol=float(returns.std()),path=returns/(np.linalg.norm(returns)+1e-12))
        if len(book)<60:return {},None
        market=st.median(t['r'] for t in book.values())
        groups=defaultdict(list)
        for t in book.values():groups[t['g']].append(t['r'])
        for t in book.values():
            peers=groups[t['g']].copy(); peers.remove(t['r'])
            t.update(n=len(peers),breadth=sum(a>0 for a in peers)/max(len(peers),1),
                     peer=st.median(peers) if peers else 0,market=market)
        state=[market,st.mean(t['r']>0 for t in book.values()),
               st.pstdev(st.median(v) for v in groups.values()),
               st.median(t['vol'] for t in book.values()),st.median(t['r5'] for t in book.values()),
               st.median(math.log(t['rv']) for t in book.values())]
        return book,state
