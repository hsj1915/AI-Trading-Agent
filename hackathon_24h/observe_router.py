"""Show exactly what the controller knew, without consulting future returns."""
from actions import paths,confirm,load
import sys,json,math

def explain(name,date):
    p,model=paths(name)
    confirm(load(p/'checksums.json'))
    confirm(load(p/'before.json')['files'])
    archive=load(model)
    row=next(z for z in load(p/'decisions.json') if z['day']==date)
    result={key:row[key] for key in ('day','version','flow_news','events','prior','picks')}
    result.update(action=row['actions']['24'],original_code=row['codes']['24'],estimates={})
    for k,x in row['features'].items():
        reg=archive['models']['main'][row['version']][k]['24']
        terms={c:(v-u)*w/s for c,v,u,w,s in zip(archive['columns'],x,reg['mean'],reg['w'],reg['sd'],strict=True)}
        score=row['scores']['24'][k]
        if not math.isclose(sum(terms.values())+reg['bias'],score,abs_tol=1e-8):
            raise ValueError('decomposition')
        result['estimates'][k]=dict(n=reg['n'],expected_net_pp=score,bias=reg['bias'],
            terms_pp=dict(sorted(terms.items(),key=lambda z:-abs(z[1]))))
    return result

if __name__=='__main__':
    print(json.dumps(explain(*sys.argv[1:]),indent=2))
