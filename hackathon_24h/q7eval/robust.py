from q7.guard import *
from q7.samples import fetch
from d01_eval.replay import *
from src.market_data import Market
from src.minutes import Minutes
from collect import read,U
import json
def evaluate(m,directory):
    p=owned(OUT.parent/directory)
    rows=fetch()
    inputs=json.loads(owned(OUT/'inputs.json').read_bytes())
    a=json.loads(owned(p/'accounts.json').read_bytes())
    names={x['code']:x['name'] for x in read(U)}
    result={}
    for model,arm in [('base','L00'),('lora','L11')]:
        actual=a[arm]
        answers={x['id']:x['answer'] for x in map(json.loads,owned(p/(model+'.jsonl')).read_text('utf8').splitlines())}
        for d in sorted(k for k in rows if k.isdigit()):
            for slot in [24,30]:
                k=f'{d}/{slot}/'
                label=answers[k+'0']
                rows[f'{d}/{arm}/{slot}']=dict(decision_source='llm',action='WAIT')
                if label=='W':continue
                c=inputs[k+'0']['options'][label]
                rows[f'{d}/{arm}/{slot}'].update(code=c,action='BUY',alias=label)
                if k+c in answers:rows[f'{d}/{arm}/{slot+6}']=dict(decision_source='llm',code=c,action='SELL' if answers[k+c]=='S' else 'HOLD')
                break
        assert actual==account(m,rows,arm)
        best=max(actual['trades'],key=lambda x:x['pnl'],default=None)
        result[model]=dict(v_Q=paired(a,{arm:1,'Q':-1}),best=best,name=names[best['code']] if best else None,
                         without_best=summary(account(m,rows,arm,skip=best['day'] if best else None))['net'])
        print(model,result[model])
    file=owned(p/'robust.json')
    if file.exists():assert json.loads(file.read_bytes())==result
    else:file.write_text(json.dumps(result,ensure_ascii=False),'utf8')
if __name__=='__main__':
    verify()
    evaluate(Minutes(Market()),sys.argv[1])
