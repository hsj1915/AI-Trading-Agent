"""A09: prequential market classification, then independent value models for fixed strategies."""
import math
import numpy as np
from src.supervisor import external,market_state,leaders,candidates
from src.feeds08 import available
from src.execution09 import outcome
from src.training import predict

RULES=('Q','GAP','REBOUND','REVERT','DEF')
CLASSES=('down','flat','up')

def picks(m,i,book,state):
    rank=candidates(book)
    a=leaders(m,i,book)
    rev=[]
    defence=[]
    for c,t in book.items():
        if t['rv']<.75:continue
        if t['r']<0 and t['r5']>0:
            prices=[m.daily[c][d][1] for d in m.days[i-20:i]]
            sd=float(np.std(prices))
            if sd>0:
                distance=(float(np.mean(prices))-t['p'])/sd
                if distance>=1:rev.append((distance,c))
        if state[0]<0 and state[1]<.5 and t['r']>=0 and t['vol']>0:
            defence.append((-t['vol'],c))
    return dict(Q=next(iter(rank['sector'] or rank['momentum']),''),
                GAP=a['GAP'],REBOUND=a['REBOUND'],
                REVERT=max(rev,default=(0,''))[1],DEF=max(defence,default=(0,''))[1])

def standard(rows,t,min_n):
    known=[r for r in rows if r[0]<=t-4]
    if len(known)<min_n:return None
    x=np.asarray([r[1] for r in known],dtype=float)
    mu=x.mean(0)
    sd=np.maximum(x.std(0),1e-8)
    meta=dict(n=len(x),last_label=max(r[0] for r in known)+1,mean=mu.tolist(),sd=sd.tolist())
    return meta,(x-mu)/sd,np.asarray([v[2] for v in known])

def softmax(x):
    exp=np.exp(x-x.max(-1,keepdims=True))
    return exp/exp.sum(-1,keepdims=True)

def classify(rows,t):
    part=standard(rows,t,40)
    if not part:return None
    model,x,y=part
    if len(set(y))!=3:return None
    z=np.column_stack((np.ones(len(y)),x))
    w=np.zeros((z.shape[1],3))
    target=np.eye(3)[y]
    step=1/(.5*np.linalg.norm(z,2)**2+30)
    for _ in range(600):
        grad=z.T@(softmax(z@w)-target)
        grad[1:]+=30*w[1:]
        w-=step*grad
        if abs(grad).max()<1e-7:break
    return dict(**model,weights=w.tolist(),prior=target.mean(0).tolist())

def forecast(model,x):
    if not model or not x:return None
    z=(np.asarray(x)-model['mean'])/model['sd']
    p=softmax(np.r_[1.,z]@model['weights'])
    if not np.isfinite(p).all():return None
    return p.tolist()

def ridge(rows,t,width):
    part=standard(rows,t,25)
    if not part:return None
    model,x,y=part
    x=x[:,:width]
    w=np.linalg.solve(x.T@x+30*np.eye(width),x.T@(y-y.mean()))
    return dict(model,mean=model['mean'][:width],sd=model['sd'][:width],w=w.tolist(),bias=float(y.mean()))

def choose(scores,flags,arms=RULES):
    if any(type(v) is not bool for v in flags.values()):return 'PAUSE'
    usable=[name for name in arms if flags.get(name) and name in scores]
    if not usable or not all(type(scores[k]) in (float,int) and math.isfinite(scores[k]) for k in usable):
        return 'PAUSE'
    k=max(usable,key=scores.get)
    return k if scores[k]>0 else 'PAUSE'

def target(a,b):
    return 0 if b<a*.995 else 2 if b>a*1.005 else 1

def walk(m,tape,context,daily,until=None):
    stop=len(m.days) if until is None else until+1
    start=m.days.index('20260102')
    past={k:[] for k in RULES}
    examples={k:[] for k in RULES}
    history,values,cache=[],{},{}
    forecast_log,trace,books=[],[],{}
    first,second={},{}
    classifier=regime_date=None
    for i in range(20,stop):
        day=m.days[i]
        j=i-2
        if j in cache:
            if values[j]:
                history.append((j,values[j],target(m.bench[m.days[j]][1],m.bench[m.days[j+1]][1])))
            for k,(c,price,x) in cache[j].items():
                y=outcome(tape,j,c,price)
                if y is None:continue
                past[k].append(y)
                if x:examples[k].append((j,x,y))
        book,state=m.snapshot(i)
        base=market_state(m,i,state)
        macro,dates=external(context,day)
        extra=available(m.days,i,daily)
        shared=base+macro+extra if base and macro and extra else None
        if shared:assert len(shared)==22 and np.isfinite(shared).all()
        values[i]=shared
        if i>=80 and (i-80)%20==0:
            regime_date=day
            classifier=first[day]=classify(history,i)
        p=forecast(classifier,shared)
        if p:
            assert classifier['last_label']<=i-3 and regime_date<=day
            forecast_log.append(dict(day=day,version=regime_date,x=shared,prob=p,prior=classifier['prior']))
        if i>=start and (i-start)%20==0:
            version=day
            models=second[day]={k:{str(n):ridge(examples[k],i,n) for n in (24,26)} for k in RULES}
        signals=picks(m,i,book,state)
        cache[i]={}
        books[i]={c:{'p':book[c]['p']} for c in signals.values() if c}
        scores={'24':{},'26':{}}
        features={}
        for k,c in signals.items():
            if not c:continue
            x=None
            if p and len(past[k])>=20:
                prev=past[k][-20:]
                x=base+macro+[float(np.mean(prev)),float(np.quantile(prev,.1))]+extra+[p[0],p[2]]
                if i>=start:
                    features[k]=x
                    for n,r in models[k].items():
                        if r is not None:
                            assert r['last_label']<=i-3
                            scores[n][k]=predict(r,x[:int(n)])
            cache[i][k]=(c,book[c]['p'],x)
        if i<start:continue
        flags={k:bool(v) for k,v in signals.items()}
        actions={}
        for width,prefix in [('24','direct'),('26','staged')]:
            for n in (2,5):
                actions[prefix+str(n)]=choose(scores[width],flags,RULES[:n])
        rule=('DEF' if base[1]<.5 else 'Q' if base[6]>0 else 'REVERT') if base else 'PAUSE'
        actions['fixed']=rule if signals.get(rule) else 'PAUSE'
        trace.append(dict(day=day,regime_date=regime_date,selector_date=version,prob=p,dates=dates,
                          picks=signals,inputs=features,scores=scores,actions=actions))
    return dict(classifiers=first,selectors=second),forecast_log,trace,books
