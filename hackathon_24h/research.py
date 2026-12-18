"""Research entry point. No account, live API, or external model call."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from ownership import ROOT,owned,check
import json, sqlite3, sys, hashlib, datetime, re
from collect import save,read,INDEX,U,digest,KST
from collections import Counter
def dump(p,v):
    p.write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=2,default=lambda x:x.item()),encoding='utf8')
def project_digest():
    paths=sorted([*ROOT.glob('*.py'),*ROOT.glob('src/**/*.py'),*ROOT.glob('tests/*.py'),ROOT/'requirements.txt',ROOT/'config/protocol.md',INDEX/'intraday_hashes.json'])
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}
def run(name):
    check()
    from src.market_data import Market
    from src.agent import walk
    from src.training import FEATURES,EXTRA
    from src.evaluation import evaluate
    assert re.fullmatch(r'[a-zA-Z0-9_-]+',name)
    assert digest(ROOT/'config/protocol.md')==(ROOT/'config/protocol.sha256').read_text().strip().lower()
    out=owned(ROOT/'artifacts/experiments'/name)
    model=owned(ROOT/'artifacts/models'/(name+'.json'))
    db=owned(ROOT/'artifacts/ledgers'/(name+'.sqlite'))
    check(model=model)
    if out.exists() or model.exists() or db.exists():raise FileExistsError('Choose a new run ID')
    out.mkdir()
    dump(out/'before.json',dict(time=datetime.datetime.now(KST).isoformat(),files=project_digest()))
    m=Market()
    r=walk(m)
    plans,books,logs,ck,examples,decisions,labels=r
    dump(model,dict(columns=FEATURES,extra=EXTRA,models=ck))
    dump(out/'decisions.json',decisions)
    save(out/'features.csv',examples)
    print('Checkpoints:',len(ck),'decisions:',len(decisions),flush=True)
    dump(out/'freeze.json',dict(decisions=digest(out/'decisions.json'),model=digest(model),examples=digest(out/'features.csv')))
    data,windows,ledger,path,diag=evaluate(m,r)
    for f,rows in [('windows',windows),('ledger',ledger),('equity',path),('disagreements',diag)]:
        if rows:save(out/(f+'.csv'),rows)
    with sqlite3.connect(db) as con:
        for table,rows in [('decisions',decisions),('fills',ledger),('nav',path),('diff',diag)]:
            if not rows:continue
            cols=[c for c in rows[0]]
            con.execute('CREATE TABLE '+table+' ('+','.join('"'+c+'"' for c in cols)+')')
            con.executemany('INSERT INTO '+table+' VALUES ('+','.join('?'*len(cols))+')',
                [[json.dumps(v) if isinstance(v,(dict,list)) else v for v in row.values()] for row in rows])
    data['sample']=dict(Counter(r['symbol'][-2:] or 'missing' for r in m.rows.values()))
    data['coverage']={b:{k:m.audit[b,k] for k in ('available','liquid','selected')} for b in 'LMS'}
    data['missed_sessions']=[m.days[i] for i,v in logs.items() if v['state'] is None]
    data['model']=dict(folds=len(ck),first=next(iter(ck)),last=list(ck)[-1])
    dump(out/'summary.json',data)
    dump(out/'checksums.json',{str(p.relative_to(ROOT)):digest(p) for p in [*out.iterdir(),model,db]})
    print(data['sample'],data['reference'],data['comparisons'])
    for k,v in data['results'].items():
        print(k,*[round(v['9'][n],3) for n in ['median','mean','p10','p90','mean_buys']],v['account'])
if __name__=='__main__':run(sys.argv[1])
