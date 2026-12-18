"""A09 | Reproducible forward regime predictions and a separate strategy selector."""
import sys,datetime
from collections import Counter,defaultdict
from actions import paths,confirm,load
from collect import read
from research import dump,save,digest,KST,project_digest,ROOT

def sources():
    parent,_=paths('A08b')
    confirm(load(parent/'checksums.json'))
    confirm(load(parent/'before.json')['files'])
    spec=ROOT/'config/A09.md'
    assert digest(spec)==spec.with_suffix('.sha256').read_text().strip()
    files=project_digest()
    for p in (spec,parent/'checksums.json',parent/'before.json',parent/'decisions.json',parent/'observations.json'):
        files[str(p.relative_to(ROOT))]=digest(p)
    return files

def assemble(m,trace):
    from src.regimes09 import RULES
    decisions={}
    plans=defaultdict(dict)
    old=load(paths('A08b')[0]/'decisions.json')
    for d,z in zip(trace,old,strict=True):
        assert d['day']==z['day'] and all(d['picks'][k]==v for k,v in z['picks'].items())
        i=m.days.index(d['day'])
        choices=dict(d['actions'],A08b=z['actions']['24'],cash='PAUSE')
        for k in RULES:
            choices[k]=k if d['picks'][k] else 'PAUSE'
        for k,action in choices.items():
            assert action=='PAUSE' or d['picks'][action]
            plans[k][i]=d['picks'].get(action,'')
        assert plans['A08b'][i]==z['codes']['24']
        decisions[i]=choices
    return dict(plans),decisions

def diagnostic(m,trace,forecasts,first,last):
    import numpy as np
    from src.regimes09 import target,CLASSES
    from src.evaluation import stats
    look={x['day']:x for x in forecasts}
    records=[]
    for i in range(first,last):
        d=m.days[i]
        if d in look:
            actual=target(m.bench[d][1],m.bench[m.days[i+1]][1])
            records.append((look[d],actual))
    y=np.array([r[1] for r in records])
    out={}
    for key in ('prob','prior'):
        p=np.asarray([r[0][key] for r in records])
        pred=p.argmax(axis=1)
        out[key]=dict(n=len(y),correct=int(sum(pred==y)),accuracy=float(np.mean(pred==y)),
                balanced=float(np.mean([np.mean(pred[y==c]==c) for c in set(y)])),
                counts=np.bincount(y,minlength=3).tolist(),predicted=np.bincount(pred,minlength=3).tolist(),
                confusion=[[int(sum((y==a)&(pred==b))) for b in range(3)] for a in range(3)],
                logloss=float(-np.mean(np.log(np.maximum(p[np.arange(len(y)),y],1e-15)))),
                brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))))
    out['by_state']={}
    for j,s in enumerate(CLASSES):
        days=[t for t in trace if m.days[first]<=t['day']<m.days[last] and t['prob'] and np.argmax(t['prob'])==j]
        out['by_state'][s]=dict(Counter(t['actions']['staged5'] for t in days))
    close=[m.bench[d][1] for d in m.days[first:last+1]]
    out['index_close_reference']=dict(net=100*(close[-1]/close[0]-1),median9=stats([100*(v/u-1) for u,v in zip(close,close[8:])])['median'])
    return out

def evaluate(m,tape,replay,first,last,bridge=False):
    from src.execution09 import play
    from src.evaluation import stats,paired
    from src.offense.replay import simulate
    _,forecasts,trace,books=replay
    plans,actions=assemble(m,trace)
    results={}
    series={}
    orders,eq,windows=[],[],[]
    weights={i:.45 for i in books}
    for k,plan in plans.items():
        log=[]
        curve=[]
        def sim(i,j,**kwargs):return play(tape,plan,books,i,j,**kwargs)
        acc=sim(first,last,log=log,curve=curve)
        orders.extend(dict(policy=k,rule=actions[m.days.index(r['day'])][k] if r['hour']==12 else 'exit',**r) for r in log)
        eq.extend(dict(policy=k,**r) for r in curve)
        tally=Counter(actions[i][k] for i in range(first,last))
        rec=results[k]=dict(account=acc,stress=sim(first,last,extra=.001),signals=dict(tally),
             fills=dict(Counter(actions[m.days.index(r['day'])][k] for r in log if r['side']=='buy')))
        if bridge:
            legacy_log=[]
            old=simulate(m,plan,books,weights,first,last,log=legacy_log,guard=True)
            risk=tape.audit(legacy_log,m.days[first:last+1])
            vals=[simulate(m,plan,books,weights,i,i+8,guard=True)['net'] for i in range(first,last-7)]
            rec['legacy']=dict(account=old,hourly=risk,median9=stats(vals)['median'])
            if k in ('Q','GAP','A08b'):
                parent=load(paths('A08b')[0]/'full.json')['results'][{'Q':'Q_always','GAP':'GAP_always','A08b':'24'}[k]]
                assert parent['account']==old and parent['hourly_risk']==risk and parent['9']['median']==rec['legacy']['median9']
        for n,fee in [(5,0.),(9,0.),(10,0.),(9,.001)]:
            tag='stress9' if fee else str(n)
            rows=[sim(i,i+n-1,extra=fee) for i in range(first,last-n+2)]
            values=[row['net'] for row in rows]
            rec[tag]=dict(**stats(values),nonoverlap=stats(values[::n]),breaches=sum(r['mdd']>=10 for r in rows),
                          cash=sum(r['buys']==0 for r in rows),worst=max(r['mdd'] for r in rows),
                          residual=sum(r['residual']>0 for r in rows))
            if tag=='9':series[k]=values
            windows.extend(dict(policy=k,horizon=tag,start=m.days[first+j],**v) for j,v in enumerate(rows))
    comparisons={k:paired(series['staged5'],v) for k,v in series.items() if k!='staged5'}
    diffs={}
    for k in ('direct5','A08b','Q','staged2'):
        diffs[k]=dict(rule=sum(actions[i][k]!=actions[i]['staged5'] for i in range(first,last)),
                      order=sum(plans[k][i]!=plans['staged5'][i] for i in range(first,last)))
    return dict(start=m.days[first],end=m.days[last],results=results,paired=comparisons,changed=diffs,
                classifier=diagnostic(m,trace,forecasts,first,last)),dict(ledger=orders,equity=eq,windows=windows)

def truncate(m,tape,context,daily,replay):
    from src.regimes09 import walk
    for day in ('20261126','20260409','20260102'):
        i=m.days.index(day)
        for feed in [*m.daily.values(),m.bench]:
            for date in list(feed):
                if date>=day:del feed[date]
        for feed in [*m.hourly.values(),*tape.opens.values(),*tape.bars.values()]:
            for key in list(feed):
                if key>(day,10):del feed[key]
        tape.cache={}
        for k,feed in context.items():
            for d in list(feed):
                if d>day or (k.endswith('_1d') and d==day):del feed[d]
        limited={d:v.copy() for d,v in daily.items() if d<day}
        limited[m.days[i-1]]['events']=None
        models,forecast,trace,_=walk(m,tape,context,limited,i)
        assert models=={k:{d:v for d,v in feed.items() if d<=day} for k,feed in replay[0].items()}
        assert forecast==[z for z in replay[1] if z['day']<=day]
        assert trace==[z for z in replay[2] if z['day']<=day]
        print('PASS future truncation',day,len(forecast),len(trace),flush=True)

def main(task,name):
    if not __debug__ or task not in ('run','verify'):raise ValueError('run|verify ID')
    path,model=paths(name)
    verify=task=='verify'
    if verify:
        confirm(load(path/'before.json')['files'])
        confirm(load(path/'checksums.json'))
    elif path.exists() or model.exists():raise FileExistsError(name)
    frozen=sources()
    from src.market_data import Market
    from src.supervisor import read_sources,NAMES
    from src.feeds08 import EXTRA
    from src.regimes09 import walk,CLASSES
    from src.execution09 import Tape
    if not verify:
        path.mkdir()
        dump(path/'before.json',dict(time=datetime.datetime.now(KST).isoformat(),files=frozen))
    m=Market()
    tape=Tape(m)
    daily=load(paths('A08b')[0]/'observations.json')['daily']
    context=read_sources()
    replay=walk(m,tape,context,daily)
    models,forecasts,trace,books=replay
    files={model:dict(classes=list(CLASSES),market=NAMES[:16]+EXTRA,selector=NAMES+EXTRA+['p_down','p_up'],models=models),
           path/'decisions.json':trace,path/'forward.json':forecasts}
    for p,v in files.items():
        if verify:assert load(p)==v
        else:dump(p,v)
    if not verify:dump(path/'freeze.json',{p.name:digest(p) for p in files})
    print('models',len(models['classifiers']),len(models['selectors']),'forward',len(forecasts),'actions',len(trace),flush=True)
    for tag,start in [('full','20260401'),('recent','20261102')]:
        summary,tables=evaluate(m,tape,replay,m.days.index(start),m.days.index('20261217'),tag=='full')
        p=path/(tag+'.json')
        if verify:assert load(p)==summary
        else:dump(p,summary)
        for key,rows in tables.items():
            out=path/(tag+'_'+key+'.csv')
            if verify:
                for got,want in zip(read(out),rows,strict=True):
                    assert got=={k:str(v) for k,v in want.items()}
            else:save(out,rows)
        print(tag,'PASS',len(summary['results']),flush=True)
    if not verify:
        dump(path/'checksums.json',{str(p.relative_to(ROOT)):digest(p) for p in [model,*path.iterdir()]})
    else:truncate(m,tape,context,daily,replay)

if __name__=='__main__':main(*sys.argv[1:])
