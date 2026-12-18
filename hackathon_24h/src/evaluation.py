from collections import Counter
from src.simulation import simulate, example
from src.training import predict
from src.strategies import warnings
import numpy as np

def stats(x):
    arr=np.asarray(x)
    return dict(n=len(x),median=np.median(arr),mean=arr.mean(),p10=np.quantile(arr,.1),
                p90=np.quantile(arr,.9),win_pct=100*(arr>0).mean())

def paired(a,b):
    a,b=np.asarray(a),np.asarray(b)
    rng=np.random.default_rng(1915)
    ix=(rng.integers(len(a),size=(2000,(len(a)+19)//20,1))+np.arange(20)).reshape(2000,-1)[:,:len(a)]%len(a)
    diff=np.median(a[ix],axis=1)-np.median(b[ix],axis=1)
    return dict(median_diff=np.median(a)-np.median(b),ci95=np.quantile(diff,[.025,.975]).tolist(),
                paired_mean=(a-b).mean(),higher=int((a>b).sum()),lower=int((a<b).sum()))

def evaluate(m,r):
    plans,books,logs,ck,_,decisions,labels=r
    cut=next(i for i,d in enumerate(m.days) if d>='20260401')
    end=len(m.days)-1
    def score(model,s,e,n=9,cost=0):
        return [simulate(m,plans[model],books,j,j+n-1,cost) for j in range(s,e-n+2)]
    validation={a:stats([u['net'] for u in score(a,min(plans[a]),cut-1)]) for a in ('Q','T','sector','momentum')}
    ref=max(validation,key=lambda a:validation[a]['median'])
    result={}; windows=[]; ledger=[]; path=[]; series={}
    for a,plan in plans.items():
        hourly=[];curve=[]
        live=simulate(m,plan,books,cut,end,log=hourly,curve=curve)
        ledger.extend(dict(model=a,**u) for u in hourly)
        path.extend(dict(model=a,**u) for u in curve)
        full=simulate(m,plan,books,cut,end,stop=False)
        result[a]=dict(account=live,diagnostic=full)
        for n,extra in [(5,0),(9,0),(10,0),(9,.001)]:
            rows=score(a,cut,end,n,extra)
            key=str(n) if not extra else '9_stress'
            vals=[row['net'] for row in rows]
            windows.extend(dict(model=a,horizon=key,start=m.days[cut+j],**row) for j,row in enumerate(rows))
            result[a][key]=dict(**stats(vals),mean_buys=np.mean([x['buys'] for x in rows]),
                               open_windows=sum(x['residual']>0 for x in rows),nonoverlap=stats(vals[::n]))
            if key=='9':series[a]=vals
    etf=[m.bench[m.days[j+8]][1]/m.bench[m.days[j]][0]*100-100 for j in range(cut,end-7)]
    rng=np.random.default_rng(1915)
    diag=[];randomized=[];regimes={};counts=Counter()
    for i in range(cut,end):
        day=m.days[i]
        values={}
        for c,t in books[i].items():
            net,fill=example(m,i,c,t['p'])
            values[c]=(None if net is None else 100*net,fill)
        for a in ('T','M','F','D','Q'):
            c=plans[a][i]
            val,filled=values.get(c,(0.,False))
            group='up' if logs[i]['state'] and logs[i]['state'][0]>.002 else 'down' if logs[i]['state'] and logs[i]['state'][0]<-.002 else 'neutral'
            if val is not None:regimes.setdefault((a,group),[]).append(val)
        c=plans['D'][i]
        counts[logs[i]['action']]+=1
        if c and values[c][1]:
            # Conditional diagnostic only: match day, one fill and the exact same initial invested fraction.
            avail=[v for v,ok in values.values() if ok]
            from src.simulation import START,order
            bar=m.bar(i,c,12)
            weight=order(START,books[i][c]['p'],bar)*bar[0]*1.0005/START
            randomized.append((weight*values[c][0],weight*rng.choice(avail,500)))
        for a,b in [('D','T'),('D','M'),('M','T'),('F','T'),('D','Q')]:
            ca,cb=plans[a][i],plans[b][i]
            if ca==cb:continue
            va,fa=values.get(ca,(0.,False));vb,fb=values.get(cb,(0.,False))
            kind='unresolved' if va is None or vb is None else 'unfilled' if (ca and not fa or cb and not fb) else (
                'switch' if ca and cb else ('extra_buy' if ca else 'abstain'))
            gap=va-vb if va is not None and vb is not None else None
            diag.append(dict(day=day,agent=a,control=b,pick=ca,baseline=cb,kind=kind,net=va,baseline_net=vb,
                             gap=gap,arm=logs[i]['arm'],action=logs[i]['action']))
    attribution={}
    for a,b in [('D','T'),('F','T'),('D','M'),('M','T'),('D','Q')]:
        z=[u for u in diag if u['agent']==a and u['control']==b]
        attribution[a+'-'+b]={k:dict(n=len(q),better=sum(x['gap']>0 for x in q if x['gap'] is not None),
            worse=sum(x['gap']<0 for x in q if x['gap'] is not None)) for k in sorted({x['kind'] for x in z})
            if (q:=[x for x in z if x['kind']==k])}
    rand={}
    if randomized:
        rand=dict(n=len(randomized),actual_mean=np.mean([x for x,_ in randomized]),
                  random_mean=stats(np.mean([v for x,v in randomized],axis=0)))
    quality={}
    for arm in ('sector','momentum'):
        err=[]
        for u in decisions:
            if u['day']<m.days[cut] or not u[arm]:continue
            i=m.days.index(u['day'])
            if u[arm] not in labels.get(i,{}):continue
            y=labels[i][u[arm]]
            err.append(((y-ck[u['model']][arm]['bias'])**2,(y-u['arm_forecasts'][arm])**2))
        if err:quality[arm]=np.sqrt(np.mean(err,axis=0)).tolist()
    info=dict(days=[m.days[cut],m.days[end]],sessions=end-cut+1,validation=validation,reference=ref,
              results=result,comparisons={a+'-'+b:paired(series[a],series[b]) for a,b in
                [('D',ref),('D','Q'),('D','T'),('M','T'),('F','T'),('D','M')]},
              gross_etf9=stats(etf),random=rand,actions=dict(counts),attribution=attribution,
              regime={a+'/'+b:stats(v) for (a,b),v in regimes.items()},rmse_baseline_vs_fit=quality)
    return info,windows,ledger,path,diag
