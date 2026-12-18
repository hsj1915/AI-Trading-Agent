"""A08 replay, local data and CPU only. No account access."""
import datetime,sys
from collections import Counter
from actions import paths,load,confirm
from research import dump,save,digest,ROOT,KST,project_digest
from collect import read

def frozen():
    from src.feeds08 import folder,FOLDERS
    old,_=paths('A07')
    files=project_digest()
    for q in ('before.json','checksums.json'):
        x=load(old/q)
        confirm(x['files'] if q=='before.json' else x)
    cfg=ROOT/'config/A08.md'
    assert digest(cfg)==cfg.with_suffix('.sha256').read_text().strip()
    for p in [cfg,old/'checksums.json',old/'before.json',*[folder(tag)/'manifest.json' for tag in FOLDERS]]:
        files[str(p.relative_to(ROOT))]=digest(p)
    return files

def plans(m,trace):
    dir7,_=paths('A07')
    prior=load(dir7/'decisions.json')
    out={}
    for d,old in zip(trace,prior,strict=True):
        assert d['day']==old['day']
        i=m.days.index(d['day'])
        for k,c in d['picks'].items():
            assert old[k]['code']==c
            out.setdefault(k+'_always',{})[i]=c
            for sub in ('compact','expanded'):
                out.setdefault(k+'_'+sub,{})[i]=old[k][sub]['code']
        for k,c in d['codes'].items():
            a=d['actions'][k]
            assert c==('' if a=='PAUSE' else d['picks'][a])
            out.setdefault(k,{})[i]=c
    return out

def compare(m,trace,books,recent=False):
    from src.offense.replay import simulate
    from src.drawdown08 import HourlyRisk
    audit=HourlyRisk(m)
    from src.evaluation import stats,paired
    start=m.days.index('20261102' if recent else '20260401')
    end=m.days.index('20261217')
    weights={i:.45 for i in books}
    summary,seq={},{ }
    ledgers,windows,curves=[],[],[]
    for key,plan in plans(m,trace).items():
        if not recent and key in ('minute','matched'):continue
        def sim(i,j,**kw):return simulate(m,plan,books,weights,i,j,guard=True,**kw)
        log,eq=[],[]
        rec=summary[key]=dict(account=sim(start,end,log=log,curve=eq),stress=sim(start,end,extra=.001))
        rec['hourly_risk']=audit.audit(log,m.days[start:end+1])
        choices={v['day']:v['actions'].get(key,key) for v in trace}
        rec['decisions']=dict(Counter(choices[m.days[j]] for j in range(start,end) if key in trace[-1]['actions']))
        rec['filled_by']=dict(Counter(choices[v['day']] for v in log if v['side']=='buy'))
        ledgers.extend(dict(policy=key,**v) for v in log)
        curves.extend(dict(policy=key,**v) for v in eq)
        for n,fee in ((5,0),(9,0),(10,0),(9,.001)):
            tag='9_stress' if fee else str(n)
            rows=[sim(i,i+n-1,extra=fee) for i in range(start,end-n+2)]
            values=[r['net'] for r in rows]
            rec[tag]=dict(**stats(values),nonoverlap=stats(values[::n]),
                          cash_windows=sum(r['buys']==0 for r in rows),
                          open_windows=sum(r['residual']>0 for r in rows),
                          worst_mdd=min(r['mdd'] for r in rows),breaches=sum(r['mdd']<=-10 for r in rows))
            if tag=='9':seq[key]=values
            windows.extend(dict(policy=key,period=tag,start=m.days[start+j],**v) for j,v in enumerate(rows))
    a='minute' if recent else '24'
    tests={k:paired(seq[a],s) for k,s in seq.items() if a!=k}
    if not recent:
        old=load(paths('A07')[0]/'summary.json')['results']
        for k,v in summary.items():
            if k in old:
                assert v['account']==old[k]['account']
                for tag in ('5','9','10','9_stress'):
                    assert all(old[k][tag][field]==v[tag][field] for field in ('median','mean','win_pct','nonoverlap'))
    return dict(days=[m.days[start],m.days[end]],results=summary,paired=tests),dict(ledger=ledgers,windows=windows,equity=curves)

def execute(name,verify=False):
    path,model=paths(name)
    if verify:
        confirm(load(path/'checksums.json'))
        confirm(load(path/'before.json')['files'])
    elif path.exists() or model.exists():raise FileExistsError(name)
    files=frozen()
    from src.market_data import Market
    from src.supervisor import read_sources,NAMES
    from src.feeds08 import feeds,EXTRA,FAST
    from src.router08 import walk
    if not verify:
        path.mkdir()
        dump(path/'before.json',dict(time=datetime.datetime.now(KST).isoformat(),files=files))
    m=Market()
    daily,fast,meta=feeds(m.days)
    print(meta,flush=True)
    context=read_sources()
    regressions,trace,books=walk(m,context,daily,fast)
    stored=dict(columns=NAMES+EXTRA,fast=FAST,models=regressions)
    if verify:
        assert stored==load(model) and trace==load(path/'decisions.json')
    else:
        dump(model,stored)
        dump(path/'decisions.json',trace)
        dump(path/'observations.json',dict(daily=daily,fast=fast))
        dump(path/'freeze.json',dict(model=digest(model),decisions=digest(path/'decisions.json')))
    print('model dates',len(regressions['main']),len(regressions['minute']),flush=True)
    for recent,tag in [(False,'full'),(True,'recent')]:
        result,tables=compare(m,trace,books,recent)
        result['sources']=meta
        report=path/(tag+'.json')
        if verify:assert load(report)==result
        else:dump(report,result)
        for k,v in tables.items():
            f=path/(tag+'_'+k+'.csv')
            if verify:
                for actual,r in zip(read(f),v,strict=True):
                    assert actual=={a:str(b) for a,b in r.items()}
            else:save(f,v)
        print(tag,len(result['results']),'paths, controls checked',flush=True)
    if not verify:
        dump(path/'checksums.json',{str(f.relative_to(ROOT)):digest(f) for f in [model,*path.iterdir()]})
        return
    for d in ('20261126','20260409'):
        i=m.days.index(d)
        for rows in [m.bench,*m.daily.values()]:
            for date in list(rows):
                if date>=d:del rows[date]
        for rows in m.hourly.values():
            for k in list(rows):
                if k>(d,10):del rows[k]
        for key,rows in context.items():
            for k in list(rows):
                if k>d or (k==d and key.endswith('_1d')):del rows[k]
        known={t:v.copy() for t,v in daily.items() if t<d}
        known[m.days[i-1]]['events']=None
        ck,partial,_=walk(m,context,known,{t:v for t,v in fast.items() if t<=d},i)
        assert partial==[v for v in trace if v['day']<=d]
        assert ck=={group:{day:v for day,v in values.items() if day<=d} for group,values in regressions.items()}
        print('PASS future removal',d,len(partial),flush=True)

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1] not in ('run','verify'):raise ValueError('run|verify ID')
    execute(sys.argv[2],sys.argv[1]=='verify')
