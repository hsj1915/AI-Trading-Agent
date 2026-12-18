import numpy as np, random, json
from .guard import *
from .evidence import visible
from src.strategies import candidates

def features(m,i,t):
    # Cross-sectional peer report, at the end of the previous 5-minute bar.
    a=m.bars[5][i,:,:t]
    good=[j for j in m.eligible[i] if a[j,-1,4]>0 and a[j,-12:,0].min()>0]
    z=a[:,-1,3]
    r=z[good]/a[good,-6,0]-1
    groups=np.array([m.market.rows[m.codes[j]]['sector'] for j in good])
    ans={}
    for k,j in enumerate(good):
        peers=(groups==groups[k])
        peers[k]=False
        hist=m.bars[5][max(0,i-20):i,j,t-3:t]
        amounts=(hist[:,:,3]*hist[:,:,4]).sum(axis=1)
        amounts=amounts[amounts>0]
        if len(amounts)<10:continue
        b=a[j]
        vol=b[:,4]
        vw=(vol*b[:,3]).sum()/vol.sum()
        rel=r[k]-np.median(r[peers] if peers.sum()>=3 else np.delete(r,k))
        rv=(vol[-3:]@b[-3:,3])/np.median(amounts)
        x=[rel,np.log1p(rv),z[j]/vw-1,r[k],z[j]/b[-3,0]-1,z[j]/b[-1,0]-1]
        ans[m.codes[j]]=dict(x=list(map(float,x)),rv=float(rv),n=int(peers.sum()),history=len(amounts),
                              price=float(z[j]),volume=int(vol[-1]),sector=str(groups[k]))
    return ans

def training(m,i,t,F):
    returns={}
    for c in F:
        bars=m.bars[5][i,m.ix[c],t+1:t+8]
        if bars[:,0].min()>0 and bars[0,4] and bars[-1,4]:
            returns[c]=bars[-1,0]/bars[0,0]-1
    for c,r in returns.items():
        peers=[v for k,v in returns.items() if k!=c and F[k]['sector']==F[c]['sector']]
        if len(peers)>=3:
            yield (i,t+7,c,F[c]['x'],int(r-np.median(peers)>.003))

def fit(records,i):
    rows=[x for x in records if x[0]<=i-2]
    if len(set(x[0] for x in rows))<10 or len(rows)<200:return None
    X=np.asarray([x[3] for x in rows])
    y=np.array([x[4] for x in rows])
    mu=X.mean(0)
    scale=np.maximum(X.std(0),1e-7)
    Z=np.c_[np.ones(len(X)),np.clip((X-mu)/scale,-5,5)]
    w=np.zeros(Z.shape[1])
    penalty=np.diag([0]+[30]*(len(w)-1))
    for _ in range(10):
        p=1/(1+np.exp(-Z@w))
        w-=np.linalg.solve((Z.T*(p*(1-p)))@Z+penalty,Z.T@(p-y)+penalty@w)
    return dict(mu=mu.tolist(),scale=scale.tolist(),w=w.tolist(),base=float(y.mean()),n=len(rows),last=max(x[0] for x in rows))

def score(model,f):
    if not model:return None
    z=np.clip((np.array(f['x'])-model['mu'])/model['scale'],-5,5)
    return float(1/(1+np.exp(-np.r_[1,z]@model['w'])))

def selection(m,i,F,docs,record):
    day=m.days[i]
    book,_=m.market.snapshot(m.market.days.index(day))
    rank=candidates(book)
    q=next(iter(rank['sector'] or rank['momentum']),'')
    assert q==record['picks']['Q']
    a=record['picks'].get(record['actions']['staged5'],'')
    events=sorted(visible(docs,day).keys() & F.keys())[:2]
    liq=sorted(F,key=lambda c:(-F[c]['rv'],c))
    rel=sorted(F,key=lambda c:(-F[c]['x'][0],c))
    codes=list(dict.fromkeys(c for c in events+[q,a]+liq[:1]+rel[:1]+liq[1:5] if c in F))[:max(4,len(set(events+[q,a]+liq[:1]+rel[:1])))]
    random.Random(1915+i).shuffle(codes)
    return dict(Q=q,A09=a,EVENT=events[0] if events else '',codes=codes[:6])
