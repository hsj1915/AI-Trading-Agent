"""Post hoc preference stability: drop WAIT only for ranking, never place or simulate orders."""
from q7.guard import *
import json,collections
def rank(folder):
    verify()
    p=owned(ROOT/'artifacts/experiments'/folder)
    prompts=json.loads(owned(OUT/'inputs.json').read_bytes())
    for name in ['base','lora']:
        rows=[json.loads(s) for s in owned(p/(name+'.jsonl')).read_text('utf8').splitlines()]
        log={}
        for row in rows:
            key=row['id']
            if not key.endswith(('/24/0','/24/1')):continue
            x=prompts[key]
            assert x['choices'][-1]=='W'
            j=max(range(len(row['logits'])-1),key=lambda i:row['logits'][i])
            best=x['choices'][j]
            log[key]=[x['options'][best],best,row['answer'],row['logits'][-1]-row['logits'][j]]
        days=sorted(k[:8] for k in log if k.endswith('/0'))
        pairs=[(log[d+'/24/0'],log[d+'/24/1']) for d in days]
        assert len(pairs)==34
        print(folder,name,'latent same',sum(a[0]==b[0] for a,b in pairs),'same letter',sum(a[1]==b[1] for a,b in pairs),
              'top letters',collections.Counter(a[1] for a,b in pairs))
        file=owned(p/(name+'_rank.json'))
        if file.exists():assert json.loads(file.read_bytes())==log
        else:file.write_text(json.dumps(log))
if __name__=='__main__':rank(sys.argv[1])
