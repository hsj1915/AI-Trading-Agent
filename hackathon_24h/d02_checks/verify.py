"""Independent causal prefix and archived-response checks."""
from d01_eval.report import *
from copy import deepcopy
from danseo.evidence import visible
from .safety import validated_excerpt
def audit(rows,m):
    docs=read_docs(m.days)
    assert docs==rows['docs']
    assert all(validated_excerpt(x,0,len(x['body']),x['body']) for x in docs)
    ledger=[]
    replay=0
    for d in sorted(d for d in rows if d.isdigit()):
        i=m.days.index(d)
        data=rows[d]
        assert data['model']['last']<=i-2
        news=visible(docs,d)
        assert news==visible([x for x in docs if x['published_at']<d],d)
        for slot in [24,30,36]:
            f=data['F'][str(slot)]
            if slot==24 or d in ['20261102','20261124','20261217']:
                before=m.bars[5][i,:,slot:].copy()
                try:
                    m.bars[5][i,:,slot:]=0
                    prefix=features(m,i,slot)
                    for c,x in f.items():
                        z=prefix[c]
                        z['prob']=score(data['model'],z)
                        assert z==x
                finally:m.bars[5][i,:,slot:]=before
        for arm in ARMS:
            position=None
            for slot in [24,30,36]:
                key=f'{d}/{arm}/{slot}'
                if key not in rows:continue
                x=rows[key]
                f=data['F'][str(slot)]
                pack=build(arm,slot,data['plan']['codes'],f,news,position)
                if 'error' in x:
                    assert 'action' not in x
                    continue
                cloned=ask(lambda *_:(x['raw'],x['delay'],x['tokens']),pack)
                assert x==cloned
                replay+=1
                if x['action']=='BUY':
                    c=x['code']
                    position=dict(alias=x['alias'],entry=float(m.bar(i,c,slot+1)[0]),ref=x['ref'],risk=x['risk'],initial_volume=f[c]['volume'])
                if x['action'] in ('HOLD','SELL'):assert position['alias']==x['alias']
                ledger.append((key,d,arm,slot,x['action'],x['code'],x['ref'],x['input_hash'],x['output_hash']))
    return ledger

def save(rows,m,ledger):
    accounts=load(child(OUT,'accounts.json'))
    assert all(account(m,rows,k)==v for k,v in accounts.items())
    path=child(OUT,'audit.sqlite')
    if path.exists():
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
            assert db.execute('select * from intentions order by id').fetchall()==sorted(ledger)
        return
    db=sqlite3.connect(path)
    with db:
        db.executescript("""
        create table intentions(id text primary key, day text, arm text, slot int, action text, code text, evidence_kind text, input_hash text, output_hash text);
        create table evidence(id text primary key, code text, uri text, available text, hash text, diff text);
        create table approvals(id text primary key, status text, reason text);
        create table fills(id text primary key, intent text, code text, day text, slot int, side text, price real, qty int, reason text);
        create table nav(arm text, day text, nav real, running_mdd real, primary key(arm,day));
        """)
        db.executemany('insert into intentions values(?,?,?,?,?,?,?,?,?)',ledger)
        for x in rows['docs']:
            db.execute('insert into evidence values(?,?,?,?,?,?)',(x['source_id'],x['security_id'],x['source_uri'],x['available_at'],x['content_hash'],json.dumps(x['diff'],ensure_ascii=False)))
        for arm,run in accounts.items():
            for d in run['days']:
                db.execute('insert into nav values(?,?,?,?)',(arm,d['day'],d['nav'],d['dd']))
            for t in run['trades']:
                k=f"{t['day']}/{arm}/{t['slot']-1}"
                if arm in ARMS:assert rows[k]['action']=='BUY' and rows[k]['code']==t['code']
                db.execute('insert into approvals values(?,?,?)',(k,'accepted','local replay'))
                for side,day,slot,p,reason in [('BUY',t['day'],t['slot'],t['entry'],'llm' if arm in ARMS else 'rule_baseline'),('SELL',t['exit_day'],t['exit_slot'],t['exit_price'],t['pending'])]:
                    origin=k
                    if reason=='llm' and side=='SELL':
                        origin=f"{day}/{arm}/{slot-1}"
                        assert rows[origin]['action']=='SELL' and rows[origin]['code']==t['code']
                    db.execute('insert into fills values(?,?,?,?,?,?,?,?,?)',(k+'/'+side,origin,t['code'],day,slot,side,p,t['qty'],reason))
            for d,s,c,reason in run['rejects']:
                db.execute('insert into approvals values(?,?,?)',(f'{d}/{arm}/{s-1}','rejected',reason))
    db.close()

if __name__=='__main__':
    guard()
    with connect() as db:rows={k:json.loads(v) for k,v in db.execute('select * from records')}
    m=Minutes(Market())
    ledger=audit(rows,m)
    print('validated responses',len(ledger))
    if child(OUT,'accounts.json').exists():save(rows,m,ledger)
