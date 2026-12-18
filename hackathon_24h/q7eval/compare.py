"""Regenerate aggregate comparisons from cached D03 and D04 accounts only."""
from q7.guard import *
from d01_eval.replay import summary,paired,windows,returns
from collect import read,U
from pathlib import Path
import numpy as np,json,csv
def obj(p):return json.loads(owned(p).read_bytes())
def build():
    verify()
    dest=owned(OUT.parent/'D04')
    names={r['code']:r['name'] for r in read(U)}
    runs={}
    slices={}
    for root,label in [(OUT,'7B'),(dest,'9B')]:
        ledger=obj(root/'accounts.json')
        info=obj(root/'result.json')
        data=obj(root/'trained.json')
        assert sorted(x[0] for x in data['history'])==list(range(273))
        assert all(np.isfinite(x[1]) for x in data['history'])
        assert sha(ROOT/'artifacts/models'/(root.name+'_adapter')/'adapter_model.safetensors')==data['hash']
        for model,slot,suffix in [('base','L00',' 기본'),('lora','L11',' QLoRA')]:
            name=label+suffix
            runs[name]=ledger[slot]
            slices[name]=info['stats'][slot]
            for k in ['Q','A09']:
                if k in runs:assert ledger[k]==runs[k]
                runs[k]=ledger[k]
                slices[k]=info['stats'][k]
    chart={}
    pairs={}
    for name in ('Q','A09','7B 기본','7B QLoRA','9B 기본','9B QLoRA'):
        r=runs[name]
        assert len(r['days'])==34 and summary(r)==slices[name]['main']
        trades={x['day']:x for x in r['trades']}
        nav=[]
        for d in r['days']:
            x=trades.get(d['day'])
            nav.append([d['day'],round((d['nav']/1e7-1)*100,5),round(d['ret']*100,5),round(d['dd']*100,5),
                        names[x['code']] if x else '',round(x['pnl']) if x else 0,x['pending'] if x else ''])
        x=returns(r)
        chart[name]=dict(nav=nav,w9=windows(x).round(5).tolist(),stats=slices[name])
        for other in chart:
            if name!=other:pairs[name+' vs '+other]=paired({'L11':runs[name],'control':runs[other]},{'L11':1,'control':-1})
    for key,item in [('pairs.json',json.dumps(pairs,ensure_ascii=False,indent=2)),('compare.html',
              owned(ROOT/'q7eval/compare.template').read_text('utf8').replace('__DATA__',json.dumps(chart,ensure_ascii=False).replace('<','\\u003c')))]:
        out=owned(dest/key)
        if out.exists():assert out.read_text('utf8')==item
        else:out.write_text(item,'utf8')
    print('Verified weights, training coverage, identical Q/A09 and daily ledgers for both runs')
if __name__=='__main__':build()
