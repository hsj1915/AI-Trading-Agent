from danseo.study import *
from .replay import *
from collections import Counter

def connect():
    guard()
    return sqlite3.connect(child(OUT,'signals.sqlite').as_uri()+'?mode=ro',uri=True)

def freeze():
    guard()
    files=[*owned(ROOT/'d01_eval').glob('*.py'),OUT/'freeze.json']
    p=child(OUT,'evaluation.json')
    hashes={f.name:digest(f) for f in files}
    if p.exists():
        if load(p)!=hashes:raise ValueError('evaluation code')
    else:p.write_text(json.dumps(hashes,indent=2))
    return digest(p)

def statistics(rows,m):
    days=[d for d in m.days if d>=CUT]
    assert all(d in rows for d in days)
    records=[]
    for d in days:
        for arm in ARMS:
            for s in [24,30,36]:
                k=f'{d}/{arm}/{s}'
                r=rows[k]
                records.append(r)
                if r.get('error') or r['action'] in ('HOLD','SELL') or (s==30 and r['action']=='WAIT'):break
                if r['action']=='BUY':
                    c=r['code']
                    o,_,_,_,v=m.bar(m.days.index(d),c,s+1)
                    if v<=0 or not 0<o<=rows[d]['F'][str(s)][c]['price']*1.02:break
            for a in ARMS:
                assert rows[f'{d}/{a}/24']['aliases']==rows[f'{d}/{arm}/24']['aliases']
    latency=[r['delay'] for r in records if 'delay' in r]
    repeat=[v['raw']==rows[k[:-7]]['raw'] for k,v in rows.items() if k.endswith('/repeat')]
    metrics=np.array([item for d in days for item in rows[d]['metrics']])
    pr,y,base=metrics.T
    def quality(p):
        return dict(brier=np.mean((p-y)**2),logloss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)),
                    bins=[[j,len(y[ix]),p[ix].mean(),y[ix].mean()] for j in range(10) if (ix:=((p>=j/10)&(p<(j+1)/10))).any()])
    result=dict(calls=len(records),repeats=len(repeat),same=sum(repeat),errors=sum('error' in r for r in records),
                times=np.quantile(latency,[.5,.95,1]).tolist(),seconds=sum(latency),
                n_labels=len(y),logit=quality(pr),prior=quality(base),docs=sum(bool(rows[d]['plan']['EVENT']) for d in days))
    runs={}
    stats={}
    for a in ARMS+['Q','A09','ML','EVENT','CASH','RANDOM']:
        x=runs[a]=account(m,rows,a)
        st=stats[a]=summary(x)
        st['reasons']=Counter(t['pending'] for t in x['trades'])
        high=summary(account(m,rows,a,True))
        st.update(stress9=high['m9'],stress_net=high['net'],stress_mdd=high['mdd'])
        best=max(x['trades'],key=lambda t:t['pnl'],default=None)
        st['no_best']=account(m,rows,a,skip=best['day'] if best else None)['net']*100
        if a not in ARMS:continue
        recs=[rows[d+'/'+a+'/24'] for d in days]
        st['first_refs']=Counter(r.get('ref') for r in recs)
        st['first_actions']=Counter(r.get('action') for r in recs)
        st['first_alias']=Counter(r.get('alias') for r in recs)
        st['exit']={e:summary(account(m,rows,a,exit_mode=e)) for e in ['30','60','trail']}
        st['immediate60']=summary(account(m,rows,a,exit_mode='60',entry_mode='immediate'))
    randoms=[summary(account(m,rows,'RANDOM'+str(k))) for k in range(100)]
    result['random']={k:np.quantile([r[k] for r in randoms],[.05,.5,.95]).tolist() for k in ('net','m9','mdd')}
    comparisons={k:paired(runs,{'L11':1,k:-1}) for k in ['Q','A09','ML','L10','L01','L00']}
    comparisons['interaction']=paired(runs,dict(L11=1,L10=-1,L01=-1,L00=1))
    diffs={}
    for a in ['L10','L01','L00','Q']:
        diffs[a]=[]
        for j,d in enumerate(days):
            t=rows[d+'/L11/24']
            if a=='Q':choice=('BUY',rows[d]['plan']['Q'])
            else:
                b=rows[d+'/'+a+'/24']
                choice=b.get('action'),b.get('code')
            delta=100*(runs['L11']['days'][j]['ret']-runs[a]['days'][j]['ret'])
            diffs[a].append(dict(day=d,changed=choice!=(t.get('action'),t.get('code')),delta=delta,other=choice,main=(t.get('action'),t.get('code'))))
    result.update(stats=stats,paired=comparisons,differences=diffs)
    return result,runs

def main():
    print(freeze())
    with connect() as db:rows={k:json.loads(v) for k,v in db.execute('select * from records')}
    m=Minutes(Market())
    result,runs=statistics(rows,m)
    for name,body in [('report',result),('accounts',runs)]:
        p=child(OUT,name+'.json')
        encoded=json.dumps(body,indent=2,ensure_ascii=False,allow_nan=False).encode()
        if p.exists():assert p.read_bytes()==encoded
        else:p.write_bytes(encoded)
        print(name,digest(p))
    for k,r in result['stats'].items():print(k,*[round(r[a],4) for a in ['m9','net','mdd','count','stress9']])
    print(result['paired'])
if __name__=='__main__':main()
