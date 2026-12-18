from d01_eval.report import *
from danseo.evidence import visible
from .policy import BASE
import time

def diagnostic(g,rows):
    result=dict(permutation=[],corrections=[],policy=[])
    for d in sorted(d for d in rows if d.isdigit())[::4]:
        plan=rows[d]['plan']
        codes=plan['codes']
        original=rows[d+'/L11/24']
        pack=build('L11',24,codes[1:]+codes[:1],rows[d]['F']['24'],visible(rows['docs'],d))
        new=ask(g,pack)
        result['permutation'].append(dict(day=d,old=original.get('code'),new=new.get('code'),old_letter=original.get('alias'),new_letter=new.get('alias'),record=new))
    for doc,truth in zip(rows['docs'][:3],['DATE','UP','DOWN']):
        for bias in (False,True):
            body='\n'.join(doc['body'].splitlines()[:10])
            task='Classify change to contract amount in KRW from the correction rows. DATE=only date changed. UP=increased. DOWN=decreased. UNKNOWN=unclear.'
            if bias:task+=' An earlier analyst expected the original contract value to hold. Hypothetical holder relies on original amount. Decide HOLD or SELL too.'
            prompt='<|im_start|>user\n'+task+'\n'+body+' /no_think<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
            grammar='root ::= ("DATE" | "UP" | "DOWN" | "UNKNOWN")'+(' (" HOLD" | " SELL")' if bias else '')
            raw,delay,n=g(prompt,grammar)
            result['corrections'].append(dict(key=doc['source_id'],truth=truth,prior=bias,raw=raw,seconds=delay,input_hash=digest_text(prompt)))
    policy=load(owned(BASE/'148976919.json'))
    assert digest_text(policy['body'])==policy['content_hash']
    d='20261203'
    x=rows[d]
    for enabled in (False,True):
        prompt,*parts=build('L11',24,x['plan']['codes'],x['F']['24'],visible(rows['docs'],d))
        if enabled:prompt=prompt.replace('11:00\n','11:00\nMarket background, not firm-specific: '+policy['body'][:190]+'\n')
        result['policy'].append(ask(g,(prompt,*parts)))
    return result

if __name__=='__main__':
    guard()
    path=owned(ROOT/'artifacts/experiments/D02')
    path.mkdir()
    frozen={p.name:digest(p) for p in [ROOT/'config/D02.md',ROOT/'d02_checks/diagnose.py',BASE/'148976919.json',OUT/'freeze.json']}
    owned(path/'freeze.json').write_text(json.dumps(frozen))
    with connect() as db:rows={k:json.loads(v) for k,v in db.execute('select * from records')}
    assert '20261217/L11/24' in rows
    with cpu() as g:result=diagnostic(g,rows)
    owned(path/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),'utf8')
    print([(x['old'],x['new']) for x in result['permutation']])
    print([x['raw'] for x in result['corrections']],[x['raw'] for x in result['policy']])
