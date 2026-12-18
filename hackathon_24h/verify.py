"""Independent audit of sealed run and forecast invariance to future mutations."""
from ownership import check,owned,ROOT
import sys,json,sqlite3,math
from collect import digest,read
from src.market_data import Market
from src.agent import walk

def verify(name):
    check()
    out=owned(ROOT/'artifacts/experiments'/name,ROOT/'artifacts/experiments')
    for f,h in json.loads((out/'checksums.json').read_text()).items():
        assert digest(owned(ROOT/f))==h,f
    for f,h in json.loads((out/'before.json').read_text()).get('files',{}).items():
        assert digest(owned(ROOT/f))==h,f
    features=read(out/'features.csv')
    for r in features:
        dates=r['known'].split()
        assert len(dates)==len(set(dates))<=24 and all(s<r['day'] for s in dates)
    m=Market()
    model=owned(ROOT/'artifacts/models'/(name+'.json'))
    check(model=model)
    ck=json.loads(model.read_text())['models']
    for day,models in ck.items():
        assert all(v['last_label']<=m.days.index(day)-3 for v in models.values())
    db=sqlite3.connect((ROOT/'artifacts/ledgers'/(name+'.sqlite')).as_uri()+'?mode=ro',uri=True)
    decisions=json.loads((out/'decisions.json').read_text())
    assert db.execute('select count(*) from decisions').fetchone()[0]==len(decisions)
    ledger=read(out/'ledger.csv')
    for policy in set(r['model'] for r in ledger):
        cash=1e7;q=0
        for row in ledger:
            if row['model']!=policy:continue
            n=int(row['qty']);p=float(row['px'])
            if row['side']=='buy':
                assert q==0 and n*p<=cash*.45 and row['hour']=='12'
                assert row['code']==next(x for x in decisions if x['day']==row['day'])[policy]
                cash-=n*p*1.0005;q+=n
            else:
                cash+=n*p*.9975;q-=n
            assert q==int(row['remaining']) and q>=0 and abs(cash-float(row['cash']))<.001
    day='20260409';cut=m.days.index(day)
    # Delete the entire decision-day daily bar, noon onwards and all subsequent data.
    for ds in m.daily.values():
        for key in list(ds):
            if key>=day:del ds[key]
    for ds in m.hourly.values():
        for key in list(ds):
            if key>(day,10):del ds[key]
    replay=walk(m,until=cut)
    assert replay[5]==[v for v in decisions if v['day']<=day]
    assert replay[3]=={k:v for k,v in ck.items() if k<=day}
    print('PASS hashes, feature rows:',len(features),'fits:',len(ck),'ledger events:',len(ledger),
          'unchanged decisions through 20260409:',len(replay[5]))
if __name__=='__main__':verify(sys.argv[1])
