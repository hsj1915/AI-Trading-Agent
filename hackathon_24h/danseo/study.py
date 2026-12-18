import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from .guard import *
from .runtime import digest,MODEL,ARCH
from .provider import cpu
from .market import *
from .decision import *
from .evidence import read_docs
from src.market_data import Market
from src.minutes import Minutes,CUT
from actions import confirm,load
from collect import INDEX
import sqlite3,datetime

def seal():
    guard()
    files=[*CODE.glob('*.py'),ROOT/'config/D01.md',ROOT/'config/D01_sources.txt',MODEL,ARCH,RAW/'manifest.json',ROOT/'data/minutes_A06/manifest.json',INDEX/'intraday_hashes.json',ROOT/'artifacts/experiments/A09/checksums.json']
    hashes={str(f.relative_to(ROOT)):digest(f) for f in files}
    OUT.mkdir(exist_ok=True)
    p=child(OUT,'freeze.json')
    if p.exists():
        old=load(p)
        if old['files']!=hashes:raise ValueError('changed protocol')
    else:
        p.write_text(json.dumps(dict(time=datetime.datetime.now().isoformat(),files=hashes),indent=2))
    print('freeze',digest(p),flush=True)

def cache(db,key,fn):
    item=db.execute('select payload from records where id=?',(key,)).fetchone()
    if item:return json.loads(item[0])
    value=fn()
    db.execute('insert into records values(?,?)',(key,json.dumps(value,ensure_ascii=False,allow_nan=False)))
    db.commit()
    return value

def prepare(db,m):
    a09=ROOT/'artifacts/experiments/A09'
    confirm(load(a09/'checksums.json'))
    prev={x['day']:x for x in load(a09/'decisions.json')}
    docs=read_docs(m.days)
    cache(db,'docs',lambda:docs)
    train=[]
    for i,d in enumerate(m.days):
        test=d>=CUT
        model=fit(train,i) if test else None
        snapshots={}
        labels=[]
        for s in (24,30,36):
            f=features(m,i,s)
            if test:
                for c,x in f.items():x['prob']=score(model,x)
                snapshots[s]=f
            if s<=30:labels.extend(training(m,i,s,f))
        train.extend(labels)
        if test:
            plan=selection(m,i,snapshots[24],docs,prev[d])
            slim={str(s):{c:f[c] for c in plan['codes'] if c in f} for s,f in snapshots.items()}
            metrics=[(snapshots[t-7][c]['prob'],y,model['base']) for _,t,c,_,y in labels if model]
            cache(db,d,lambda:dict(plan=plan,F=slim,model=model,metrics=metrics))
    print('prepared',len(train),flush=True)

def infer(db,m,g):
    docs=cache(db,'docs',list)
    for i,d in enumerate(m.days):
        if d<CUT:continue
        data=cache(db,d,dict)
        codes=data['plan']['codes']
        news=visible(docs,d)
        for arm in ARMS:
            pos=None
            for s in (24,30,36):
                f=data['F'][str(s)]
                pack=build(arm,s,codes,f,news,pos)
                key=f'{d}/{arm}/{s}'
                rec=cache(db,key,lambda:ask(g,pack))
                if i==m.days.index(CUT) and s==24:cache(db,key+'/repeat',lambda:ask(g,pack))
                if pos or rec.get('error'):break
                if rec['action']=='WAIT':
                    if s>=30:break
                    continue
                c=rec['code']
                o,_,_,_,v=m.bar(i,c,s+1)
                if v<=0 or not 0<o<=f[c]['price']*1.02:break
                pos=dict(alias=rec['alias'],entry=float(o),ref=rec['ref'],risk=rec['risk'],initial_volume=f[c]['volume'])
        print(d,db.execute("select count(*) from records where id like '%/%'").fetchone()[0],flush=True)

if __name__=='__main__':
    seal()
    m=Minutes(Market())
    db=sqlite3.connect(child(OUT,'signals.sqlite'))
    db.execute('create table if not exists records(id text primary key,payload text)')
    prepare(db,m)
    with cpu() as g:infer(db,m,g)
    db.close()
