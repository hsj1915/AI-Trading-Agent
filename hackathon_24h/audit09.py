"""Post-hoc diagnostics only. Never modify any model, primary result or active rule."""
from staged import paths,confirm,load,assemble,read,ROOT,dump,digest
from collections import defaultdict
import sys

def extra(name):
    path,_=paths(name)
    confirm(load(path/'before.json')['files'])
    confirm(load(path/'checksums.json'))
    from src.market_data import Market
    from src.execution09 import Tape,play
    import numpy as np
    m=Market()
    tape=Tape(m)
    trace=load(path/'decisions.json')
    plans,actions=assemble(m,trace)
    plan=plans['staged5']
    a=m.days.index('20260401')
    b=m.days.index('20261217')
    books={m.days.index(t['day']):{c:dict(p=m.hourly[c][t['day'],10][1]) for c in t['picks'].values() if c} for t in trace}
    log=[]
    result=play(tape,plan,books,a,b,log=log)
    assert result==load(path/'full.json')['results']['staged5']['account']
    assert not result['residual']
    nav=1e7
    pnl=[]
    for r in log:
        if r['side']=='buy':
            d=r['day']
            rule=actions[m.days.index(d)]['staged5']
        if r['side']=='sell' and r['remaining']==0:
            pnl.append(dict(day=d,code=r['code'],rule=rule,pnl=r['cash']-nav))
            nav=r['cash']
    assert len(pnl)==result['buys']
    assert abs(sum(z['pnl'] for z in pnl)/1e5-result['net'])<1e-8
    best=max(pnl,key=lambda x:x['pnl'])
    excluded=dict(plan)
    excluded[m.days.index(best['day'])]=''
    def sensitivity(p):
        acct=play(tape,p,books,a,b)
        return dict(**acct,median9=float(np.median([play(tape,p,books,t,t+8)['net'] for t in range(a,b-7)])))
    rng=np.random.default_rng(1915)
    runs=[]
    choices={m.days.index(d['day']):[c for c in d['picks'].values() if c] for d in trace}
    for _ in range(200):
        sample={i:choices[i][rng.integers(len(choices[i]))] if c else '' for i,c in plan.items()}
        runs.append(sensitivity(sample))
    q={k:np.quantile([s[k] for s in runs],[.1,.5,.9]).tolist() for k in ('median9','mdd','net','buys','exposure')}
    return dict(parent=digest(path/'checksums.json'),code=digest(ROOT/'audit09.py'),realized=pnl,
                best=best,without_best=sensitivity(excluded),random=q,draws=runs)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    name=sys.argv[1]
    d,_=paths(name+'_diagnostics')
    r=extra(name)
    f=d/'audit.json'
    if d.exists():assert load(f)==r
    else:
        d.mkdir()
        dump(f,r)
    print(r['best'],r['without_best'],r['random'])
