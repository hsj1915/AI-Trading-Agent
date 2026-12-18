"""Audit source attribution, rotate the slate, and compare locked D01/D03/D04 accounts."""
from .pipeline import *
from q7.samples import fetch,excerpt
from d01_eval.replay import account,summary,paired
from src.minutes import Minutes
from src.market_data import Market
from collections import Counter
import numpy as np

def audit(rows,checked=False):
    from .verified import DEST,verified
    if checked:verified()
    folder=DEST if checked else OUT
    inputs=read(D/'D03/inputs.json')
    source=read(folder/'reader.json')
    tags={}
    for d,c,row in documents():
        r=source[d+'/'+c]
        assert r['source']==row['source_id'] and r['answer']=='ABC'[int(np.argmax(r['logits']))]
        tags.setdefault(d,[]).append((excerpt(row),r['label']))
    records=read(DEST/"decisions.json") if checked else list(map(json.loads,(OUT/'decisions.jsonl').read_text('utf8').splitlines()))
    calls={r['id']:r for r in records}
    assert len(calls)==len(records)
    for key,r in calls.items():
        x=inputs[key]
        prompt=enrich(x,tags.get(key[:8],[]))
        assert r['input']==hashlib.sha256((prompt+x['choices']).encode()).hexdigest()
        assert x['choices'][int(np.argmax(r['logits']))]==r['answer']
        if checked and r["cached"]:
            assert any(old["id"]==key and old["input"]==r["input"] and old["logits"]==r["logits"] for old in map(json.loads,(OUT/"decisions.jsonl").read_text().splitlines()))
        elif r["cached"]:assert x['prompt']==prompt
    agreement=both=changed=0
    old={r['id']:r['answer'] for r in map(json.loads,(D/'D04/base.jsonl').read_text().splitlines())}
    for d in sorted(k for k in rows if k.isdigit()):
        choices=[]
        for rotation in ['0','1']:
            key=d+'/24/'+rotation
            choices.append(inputs[key]['options'].get(calls[key]['answer']))
            if rotation=='0':changed+=calls[key]['answer']!=old[key]
        if all(choices):
            both+=1
            agreement+=choices[0]==choices[1]
        for t in (24,30):
            stem=f'{d}/{t}/'
            key=stem+'0'
            a=calls[key]['answer']
            rows[f'{d}/L11/{t}']=dict(action='WAIT',decision_source='llm')
            if a=='W':continue
            c=inputs[key]['options'][a]
            rows[f'{d}/L11/{t}'].update(action='BUY',alias=a,code=c)
            if stem+c in inputs:
                rows[f'{d}/L11/{t+6}']=dict(action='SELL' if calls[stem+c]['answer']=='S' else 'HOLD',code=c,decision_source='llm')
            break
    return dict(days=len(tags),documents=len(source),new=sum(not x['cached'] for x in records),cached=sum(x['cached'] for x in records),
                changed=changed,agreement=agreement,both=both,actions=Counter(v['action'] for k,v in rows.items() if '/L11/' in k))

def run(checked=False):
    from .verified import setup,save
    if checked:setup()
    persist=save if checked else write
    guard('report')
    seal()
    rows=fetch()
    log=audit(rows,checked)
    m=Minutes(Market())
    runs={'L11':account(m,rows,'L11')}
    for group,label in [('D03','7B'),('D04','9B')]:
        ledger=read(D/group/'accounts.json')
        for slot,k in [('L00',label),('L11',label+'_adapter'),('A09','A09'),('Q','Q')]:
            if k in runs:assert runs[k]==ledger[slot]
            runs[k]=ledger[slot]
    for k in ['A09','Q']:assert account(m,rows,k)==runs[k]
    main=runs['L11']
    assert not main['open']
    stats={k:summary(v) for k,v in runs.items()}
    ci={k:paired(runs,{'L11':1,k:-1}) for k in runs if k!='L11'}
    assert all([d['day'] for d in main['days']]==[d['day'] for d in r['days']] for r in runs.values())
    best=max(main['trades'],key=lambda x:x['pnl'],default=None)
    result=dict(log=log,stats=stats,ci=ci,exits=Counter(t['pending'] for t in main['trades']),
                stress=summary(account(m,rows,'L11',True)),
                fixed={k:summary(account(m,rows,'L11',exit_mode=k)) for k in ['30','60']},
                trimmed=summary(account(m,rows,'L11',skip=best['day'] if best else None)))
    persist('accounts.json',main)
    persist('report.json',result)
    print(log,stats['L11'],ci)
if __name__=='__main__':run(sys.argv[1:]==['D06'])
