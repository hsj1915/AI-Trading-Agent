"""Train only on mature outcomes. The model interface has no code, quantity or price."""
from enum import Enum
import math
import numpy as np
from src.supervisor import external,market_state,leaders,candidates,fit,label,predict,SLEEVES
from src.feeds08 import available

class Action(Enum):
    Q='Q'
    GAP='GAP'
    PAUSE='PAUSE'

def route(flags,scores,pause=True):
    if set(flags)!=set(SLEEVES) or any(type(f)!=bool for f in flags.values()):return Action.PAUSE
    valid=[k for k in SLEEVES if flags[k]]
    if not valid or any(type(scores.get(k)) not in (float,int) or not math.isfinite(scores[k]) for k in valid):
        return Action.PAUSE
    top=max(valid,key=scores.get)
    return Action(top) if not pause or scores[top]>0 else Action.PAUSE

def bind(act,picks):
    return picks[act.value] if type(act)==Action and act!=Action.PAUSE else ''

def residual(rows,i):
    mature=[(j,x,y) for j,x,y in rows if j<=i-4]
    if len(mature)<10:return None
    a=np.asarray([x for _,x,_ in mature])
    y=np.asarray([y for _,_,y in mature])
    mu=a.mean(0)
    sd=np.maximum(a.std(0),1e-8)
    z=(a-mu)/sd
    w=np.linalg.solve(z.T@z+30*np.eye(z.shape[1]),z.T@(y-y.mean()))
    return dict(n=len(a),last_label=max(r[0] for r in mature)+1,w=w.tolist(),mean=mu.tolist(),sd=sd.tolist(),bias=float(y.mean()))

def walk(m,context,daily,fast,until=None):
    begin=m.days.index('20260102')
    last=len(m.days)-1 if until is None else until
    closed={k:[] for k in SLEEVES}
    history={k:[] for k in SLEEVES}
    errors={k:[] for k in SLEEVES}
    cache,books,models,mini,trace={},{},{},{},[]
    for i in range(20,last+1):
        j=i-2
        for k,(c,price,x,score) in cache.get(j,{}).items():
            y=label(m,j,c,price)
            if y is None:continue
            closed[k].append(y)
            if x is not None:history[k].append((j,x,y))
            if score is not None and m.days[j] in fast:
                errors[k].append((j,fast[m.days[j]],y-score))
        day=m.days[i]
        cache[i]={}
        book,state=m.snapshot(i)
        base=market_state(m,i,state)
        foreign,dates=external(context,day)
        more=available(m.days,i,daily)
        ranks=candidates(book)
        picks={'Q':next(iter(ranks['sector'] or ranks['momentum']),''),'GAP':leaders(m,i,book)['GAP']}
        books[i]={c:{'p':book[c]['p']} for c in picks.values() if c}
        if i>=begin and (i-begin)%20==0:
            version=day
            models[day]={k:{str(n):fit([(t,v[:n],z) for t,v,z in history[k]],i)
                            for n in (9,18,24)} for k in SLEEVES}
        if i>=begin and day in fast:
            mini[day]={k:residual(errors[k],i) for k in SLEEVES}
        scores={n:{} for n in ('9','18','24','mean','minute')}
        features={}
        for k,c in picks.items():
            if not c:continue
            past=closed[k][-20:]
            x=None
            if len(past)==20 and base and foreign and more:
                x=base+foreign+[float(np.mean(past)),float(np.quantile(past,.10))]+more
                assert len(x)==24 and np.isfinite(x).all()
            if i>=begin and x:
                features[k]=x
                for n,reg in models[version][k].items():
                    assert reg['last_label']<=i-3
                    scores[n][k]=predict(reg,x[:int(n)])
                scores['mean'][k]=models[version][k]['24']['bias']
                small=mini.get(day,{}).get(k)
                if small:
                    assert small['last_label']<=i-3
                    scores['minute'][k]=scores['24'][k]+predict(small,fast[day])
            cache[i][k]=(c,book[c]['p'],x,scores['24'].get(k))
        if i<begin:continue
        flags={k:bool(c) for k,c in picks.items()}
        choices={k:route(flags,s) for k,s in scores.items()}
        choices['forced']=route(flags,scores['24'],False)
        choices['matched']=choices['24'] if all(k in scores['minute'] for k in flags if flags[k]) else Action.PAUSE
        choices['priority']=Action.Q if flags['Q'] else Action.GAP if flags['GAP'] else Action.PAUSE
        trace.append(dict(day=day,version=version,prior=dates,flow_news=m.days[i-1],events=m.days[i-2],
                          features=features,intraday=fast.get(day),picks=picks,scores=scores,
                          actions={k:v.value for k,v in choices.items()},codes={k:bind(v,picks) for k,v in choices.items()}))
    return dict(main=models,minute=mini),trace,books
