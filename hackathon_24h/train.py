"""CPU training entry point for the A09 market classifier, independent of strategy P&L."""
import argparse
import datetime as dt
import time

from actions import paths,confirm,load
from ownership import check,owned,ROOT
from research import dump,digest,save,KST,project_digest

def locations(name):
    check()
    out,model=paths(name)
    check(model=model)
    for file in ('before.json','inputs.json','fits.csv','loss.csv','predictions.json','scores.json','checksums.json'):
        owned(out/file)
    return out,model

def fit_classifier(samples,today,steps=600,tolerance=1e-7,log_every=100):
    """Same batch gradient updates as A09, starting with zero coefficients on every fold."""
    import numpy as np
    from src.regimes09 import standard,softmax
    if steps<1 or log_every<1 or tolerance<0:raise ValueError('Invalid optimizer settings')
    start=time.perf_counter()
    batch=standard(samples,today,40)
    if batch is None:raise ValueError('Not enough mature rows')
    model,x,y=batch
    if len(set(y))!=3:raise ValueError('Missing class')
    z=np.column_stack((np.ones(len(y)),x))
    w=np.zeros((z.shape[1],3))
    onehot=np.eye(3)[y]
    eta=1/(.5*np.linalg.norm(z,2)**2+30)
    def inspect(k):
        logits=z@w
        loss=float(np.mean(np.logaddexp.reduce(logits,axis=1)-logits[np.arange(len(y)),y]))
        return dict(step=k,cross_entropy=loss,objective=loss+15*float((w[1:]**2).sum())/len(y))
    log=[inspect(0)]
    for k in range(1,steps+1):
        grad=z.T@(softmax(z@w)-onehot)
        grad[1:]+=30*w[1:]
        w-=eta*grad
        norm=float(abs(grad).max())
        if k==1 or k%log_every==0 or k==steps or norm<tolerance:log.append(inspect(k))
        if norm<tolerance:break
    model.update(weights=w.tolist(),prior=onehot.mean(0).tolist())
    info=dict(n=len(y),last_label=model['last_label'],steps=k,grad_max=norm,
              stop='tolerance' if norm<tolerance else 'limit',loss=log[-1]['cross_entropy'],
              objective=log[-1]['objective'],fit_ms=(time.perf_counter()-start)*1000)
    return model,info,log

def daily_only(sources,day):
    """All close dates strictly precede the Korean forecast date."""
    import numpy as np
    out=[]
    for key in ('k200','k150','sp500','chips','vix'):
        rows=sources[key+'_1d']
        needed=21 if key in ('k200','k150') else 2
        dates=sorted(d for d in rows if d<day)[-needed:]
        if len(dates)!=needed:return None
        if (dt.date.fromisoformat(day)-dt.date.fromisoformat(dates[-1])).days>7:return None
        v=np.asarray([rows[d] for d in dates])
        if needed==21:
            out.extend(v[-1]/v[-n-1]-1 for n in (1,5,20))
            out.append(np.std(np.diff(v)/v[:-1]))
        else:
            if key=='vix':out.append(v[-1])
            out.append(v[-1]/v[-2]-1)
    return list(map(float,out))

def dataset(compare):
    from src.market_data import Market
    from src.supervisor import read_sources,external,market_state,NAMES
    from src.feeds08 import available,EXTRA
    from src.regimes09 import target
    market=Market()
    days=market.days
    data=load(paths('A08b')[0]/'observations.json')['daily']
    context=read_sources()
    all_dates=sorted(d for d in context['k200_1d'] if d<days[0])+days
    offset=len(all_dates)-len(days)
    prices={**context['k200_1d'],**{d:v[1] for d,v in market.bench.items()}}
    labels={i-offset:target(prices[d],prices[all_dates[i+1]]) for i,d in enumerate(all_dates[:-1])}
    features={'a09':{}}
    if compare:features.update(daily_short={},daily_long={})
    for pos,day in enumerate(all_dates):
        i=pos-offset
        if compare:
            v=daily_only(context,day)
            if v:
                features['daily_long'][i]=v
                if i>=20:features['daily_short'][i]=v
        if i<20:continue
        _,state=market.snapshot(i)
        base=market_state(market,i,state)
        macro,_=external(context,day)
        extra=available(days,i,data)
        if base and macro and extra:features['a09'][i]=base+macro+extra
        if i%100==0:print('Preparing features',day,flush=True)
    return days,all_dates,offset,labels,features,NAMES[:16]+EXTRA

def score(rows,labels,ids):
    import numpy as np
    y=np.asarray([labels[i] for i in ids])
    p=np.asarray([rows[i]['prob'] for i in ids])
    guess=p.argmax(1)
    return dict(n=len(y),accuracy=float(np.mean(guess==y)),
                balanced=float(np.mean([np.mean(guess[y==k]==k) for k in range(3)])),
                logloss=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-15)).mean()),
                brier=float(((p-np.eye(3)[y])**2).sum(1).mean()))

def train(args):
    import math
    if not __debug__ or not 1<=args.max_steps<=100000 or not math.isfinite(args.tol) or args.tol<0:
        raise ValueError('Use a positive step limit and nonnegative tolerance')
    if args.compare and (args.max_steps!=600 or args.tol!=1e-7):
        raise ValueError('Use the default optimizer for the fixed comparison')
    out,weights=locations(args.run_id)
    if out.exists() or weights.exists():raise FileExistsError('Use a new run ID')
    from src.regimes09 import forecast,CLASSES
    from collect_context import MANIFEST
    parent,_=paths('A08b')
    confirm(load(parent/'before.json')['files'])
    confirm(load(parent/'checksums.json'))
    spec=owned(ROOT/'config/T01.md')
    assert digest(spec)==spec.with_suffix('.sha256').read_text().strip()
    files=project_digest()
    for f in (spec,MANIFEST,parent/'observations.json',parent/'before.json',parent/'checksums.json'):
        files[str(f.relative_to(ROOT))]=digest(f)
    out.mkdir()
    dump(out/'before.json',dict(args=vars(args),time=dt.datetime.now(KST).isoformat(),files=files))
    start=time.perf_counter()
    days,calendar,offset,labels,data,cols=dataset(args.compare)
    prep=time.perf_counter()-start
    dump(out/'inputs.json',dict(days=calendar,offset=offset,features=data,labels=labels))
    print(f'Prepared features in {prep:.3f}s. Training on CPU.',flush=True)
    experiments=[('a09','a09',args.max_steps,args.tol)]
    if args.compare:
        experiments.extend([('forced6000','a09',6000,0.),('daily_short','daily_short',600,1e-7),
                            ('daily_long','daily_long',600,1e-7)])
    models,outputs,logs,losses={},{},[],[]
    for name,source,steps,tol in experiments:
        x=data[source]
        models[name],outputs[name]={},{}
        for i in range(80,len(days)):
            if (i-80)%20==0:
                day=days[i]
                # The model receives only rows whose next session label matured before the embargo.
                samples=[(j,v,labels[j]) for j,v in x.items() if j<=i-4]
                reg,info,history=fit_classifier(samples,i,steps,tol)
                assert info['last_label']<=i-3
                models[name][day]=reg
                logs.append(dict(model=name,refit=day,first=calendar[samples[0][0]+offset],
                                 label_end=calendar[info['last_label']+offset],**info))
                losses.extend(dict(model=name,refit=day,**r) for r in history)
                print(f"{name:12} {day} n={info['n']:4} steps={info['steps']:4} "
                      f"CE={info['loss']:.5f} grad={info['grad_max']:.2e} "
                      f"{info['stop']:9} {info['fit_ms']:.2f}ms",flush=True)
            if i in x:
                outputs[name][i]=dict(day=days[i],version=day,prob=forecast(reg,x[i]),prior=reg['prior'])
    dump(weights,dict(models=models,classes=list(CLASSES),columns=cols,
        daily_columns=['k200_1','k200_5','k200_20','k200_sd','k150_1','k150_5','k150_20','k150_sd',
                       'sp500_1','chips_1','vix','vix_1']))
    save(out/'fits.csv',logs)
    save(out/'loss.csv',losses)
    dump(out/'predictions.json',outputs)
    ids=sorted(set.intersection(*(set(v) for v in outputs.values())))
    ids=[j for j in ids if days[j]>='20260401' and j in labels]
    metrics={k:score(v,labels,ids) for k,v in outputs.items()}
    report=dict(prep_s=prep,metrics=metrics,dates=[days[i] for i in ids])
    if args.compare:
        import numpy as np
        a,b=(np.asarray([outputs[k][i]['prob'] for i in ids]) for k in ('a09','forced6000'))
        report.update(max_prob_delta=float(np.abs(a-b).max()),changed_classes=int((a.argmax(1)!=b.argmax(1)).sum()))
        # Optional baseline verification only after the new weights and forecasts are on disk.
        p,original=paths('A09')
        if (p/'checksums.json').is_file():
            confirm(load(p/'checksums.json'))
            assert models['a09']==load(original)['models']['classifiers']
            stored=load(p/'forward.json')
            assert stored==[dict(r,x=data['a09'][i]) for i,r in outputs['a09'].items()]
            report.update(matched_A09_folds=len(models['a09']),matched_A09_predictions=len(stored))
    dump(out/'scores.json',report)
    dump(out/'checksums.json',{str(p.relative_to(ROOT)):digest(p) for p in [weights,*out.iterdir()]})
    print(metrics,weights,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id',default='training_'+dt.datetime.now(KST).strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--max-steps',type=int,default=600)
    parser.add_argument('--tol',type=float,default=1e-7,help='0 forces all updates')
    parser.add_argument('--compare',action='store_true',help='T01: 6000 forced steps and daily history comparison')
    train(parser.parse_args())

if __name__=='__main__':main()
