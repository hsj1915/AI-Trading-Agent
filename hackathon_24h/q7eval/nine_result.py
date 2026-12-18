from q7.samples import fetch
from q9.guard import OUT
from q9.train import read, save
from q7.guard import verify,ROOT,sha
from d01_eval.replay import account,paired,summary
from src.minutes import Minutes
from src.market_data import Market
from danseo.evidence import visible
import json,collections,numpy as np

def results(m,rows,model,arm):
    inputs=read('inputs.json')
    answers=[json.loads(s) for s in (OUT/(model+'.jsonl')).read_text('utf8').splitlines()]
    a={x['id']:x['answer'] for x in answers}
    assert len(answers)==len(a)
    metrics=collections.defaultdict(list)
    for j,x in enumerate(read('test.json')):
        y=a['fact/'+str(j)]
        metrics[x['task']].append([x['target'],y])
    log=[]
    for d in sorted(k for k in rows if k.isdigit()):
        p=inputs[d+'/24/0']
        rot=inputs[d+'/24/1']
        first=a[d+'/24/0']
        nxt=a[d+'/24/1']
        log.append(dict(day=d,first=first,other=nxt,code=p['options'].get(first),rot=rot['options'].get(nxt)))
        for s in (24,30):
            key=f'{d}/{s}/'
            x=inputs[key+'0']
            ans=a[key+'0']
            assert ans in x['choices']
            dest=f'{d}/{arm}/'
            if ans=='W':
                rows[dest+str(s)]=dict(action='WAIT',decision_source='llm')
                continue
            c=x['options'][ans]
            rows[dest+str(s)]=dict(action='BUY',code=c,alias=ans,decision_source='llm')
            if key+c in inputs:
                assert a[key+c] in 'SH'
                rows[dest+str(s+6)]=dict(action='SELL' if a[key+c]=='S' else 'HOLD',code=c,decision_source='llm')
            break
    both=[x for x in log if x['code'] and x['rot']]
    events=collections.Counter(x['action'] for k,x in rows.items() if '/'+arm+'/' in k)
    return dict(count=len(a),latency=np.quantile([x['seconds'] for x in answers],[.5,.95]).tolist(),events=events,
                accuracy={k:[sum(y==z for y,z in v),len(v),collections.Counter(y+z for y,z in v)] for k,v in metrics.items()},
                both=len(both),same_buy=sum(x['code']==x['rot'] for x in both),same=sum(x['code']==x['rot'] for x in log),
                wait=sum(x['code']==None for x in log),log=log)
def main():
    verify()
    for f,h in read('manifest.json').items():assert sha(ROOT/f)==h
    m=Minutes(Market())
    rows=fetch()
    diagnostics={k:results(m,rows,k,arm) for k,arm in [('base','L00'),('lora','L11')]}
    runs={k:account(m,rows,k) for k in ['Q','A09','L00','L11','CASH']}
    stats={}
    for k,v in runs.items():
        stats[k]=dict(main=summary(v),stress=summary(account(m,rows,k,True)),fixed30=summary(account(m,rows,k,exit_mode='30')),
                    fixed60=summary(account(m,rows,k,exit_mode='60')),reasons=collections.Counter(x['pending'] for x in v['trades']))
        print(k,[round(stats[k]['main'][s],4) for s in ['m9','net','mdd','count']])
        assert not v['open']
    for k in ['Q','A09']:assert runs[k]==json.loads((OUT.parent/'D01/accounts.json').read_bytes())[k]
    for k,x in diagnostics.items():print(k,{i:r for i,r in x.items() if i!='log'})
    ci={k:paired(runs,{'L11':1,k:-1}) for k in ('Q','L00','A09')}
    print(ci)
    for label,content in [('result',dict(diagnostics=diagnostics,stats=stats,ci=ci)),('accounts',runs)]:
        if (OUT/(label+'.json')).exists():assert read(label+'.json')==content
        else:save(label+'.json',content)
if __name__=='__main__':main()
