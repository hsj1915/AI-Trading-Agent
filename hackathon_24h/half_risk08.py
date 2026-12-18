"""Post hoc sensitivity: frozen A08b actions, one half of the default cap for every policy."""
import sys
from actions import paths,confirm,load
from research import dump,digest,ROOT
from router import plans

def report(name):
    src,_=paths(name)
    confirm(load(src/'before.json')['files'])
    confirm(load(src/'checksums.json'))
    from src.market_data import Market
    from src.offense.replay import simulate
    from src.drawdown08 import HourlyRisk
    from src.evaluation import stats
    m=Market()
    audit=HourlyRisk(m)
    trace=load(src/'decisions.json')
    result={}
    strategies=plans(m,trace)
    a=m.days.index('20260401')
    b=m.days.index('20261217')
    books={i:{c:{'p':m.bar(i,c,10)[1]} for c in d['picks'].values() if c}
           for i,d in enumerate(trace,m.days.index('20260102'))}
    for k in ('Q_always','GAP_always','24'):
        weights={i:.225 for i in books}
        def sim(i,j,**kw):
            return simulate(m,strategies[k],books,weights,i,j,guard=True,**kw)
        log=[]
        acc=sim(a,b,log=log)
        result[k]=dict(account=acc,hourly_risk=audit.audit(log,m.days[a:b+1]),
            nine=stats([sim(i,i+8)['net'] for i in range(a,b-7)]))
    return dict(results=result,parent=digest(src/'checksums.json'),code=digest(ROOT/'half_risk08.py'))

if __name__=='__main__':
    name=sys.argv[1]
    dest,_=paths(name+'_half')
    f=dest/'report.json'
    if not __debug__:raise RuntimeError('assertions required')
    result=report(name)
    if dest.exists():
        assert result==load(f)
        print('verified',name)
    else:
        dest.mkdir()
        dump(f,result)
    print(result)
