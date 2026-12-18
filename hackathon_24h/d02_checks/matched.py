"""Post hoc duration control. No model tuning or new calls."""
from d01_eval.report import *
if __name__=='__main__':
    with connect() as db:rows={k:json.loads(v) for k,v in db.execute('select * from records')}
    m=Minutes(Market())
    runs={k:account(m,rows,k,exit_mode='30') for k in ['L11','Q','A09','ML']}
    result={k:summary(v) for k,v in runs.items()}
    result['L11-Q']=paired(runs,{'L11':1,'Q':-1})
    result['random30']={k:[] for k in ['m9','net']}
    for i in range(100):
        s=summary(account(m,rows,'RANDOM'+str(i),exit_mode='30'))
        for k,v in result['random30'].items():v.append(s[k])
    for k,v in result['random30'].items():result['random30'][k]=np.quantile(v,[.05,.5,.95]).tolist()
    print(json.dumps(result))
    p=owned(OUT.parent/'D02/matched.json')
    if not p.exists():p.write_text(json.dumps(result,indent=2))
    else:assert load(p)==result
