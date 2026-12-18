from .samples import *
from src.market_data import Market
from src.minutes import Minutes
from danseo.evidence import read_docs
def save(name,data):
    path=owned(OUT/name)
    b=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
    if path.exists():assert b==path.read_bytes()
    else:path.write_bytes(b)
def run():
    verify()
    m=Minutes(Market())
    rows=fetch()
    assert rows['docs']==read_docs(m.days)
    tr,te,counts=assemble(m,rows)
    for x in rows['docs']:
        if x['provider']!='KIND' and x['published_at']>='20261101':
            t=x['body'][:140]
            flag=any(w in t for w in ('출시','판매','선보','공개'))
            te.append(dict(key=x['source_id'],date=x['published_at'],task='news',prompt='발췌문에 출시, 판매, 선보, 공개 중 하나가 명시됐나? A 예 B 아니오\n'+t,choices='AB',target='A' if flag else 'B'))
    assert not {x['key'] for x in tr}&{x['key'] for x in te}
    assert max(x['date'] for x in tr)<'20261030'
    print(counts,len(tr),len(te),collections.Counter(x['task'] for x in tr),collections.Counter(x['task'] for x in te),flush=True)
    save('train.json',tr)
    save('test.json',te)
    save('counts.json',counts)
    prompts={}
    for d in sorted(x for x in rows if x.isdigit()):
        i=m.days.index(d)
        docs=visible(rows['docs'],d)
        codes=rows[d]['plan']['codes']
        for s in (24,30):
            F=rows[d]['F'][str(s)]
            for rotation in range(2 if s==24 else 1):
                order=codes[rotation:]+codes[:rotation]
                options={chr(65+j):c for j,c in enumerate(order) if c in F}
                prompts[f'{d}/{s}/{rotation}']=dict(prompt=market_text(order,F,docs),choices=''.join(options)+'W',options=options)
            for c in codes:
                future=rows[d]['F'][str(s+6)]
                if c not in F or c not in future:continue
                o,_,_,_,v=m.bar(i,c,s+1)
                if v<=0 or not 0<o<=F[c]['price']*1.02:continue
                prompts[f'{d}/{s}/{c}']=dict(prompt=market_text([c],future,docs,o),choices='SH')
    save('inputs.json',prompts)
    files=[*DATA.glob('*.json'),*OUT.glob('*.json'),*BASE.glob('*.json'),ROOT/'config/D03.md',ROOT/'config/D03_links.txt',ROOT/'q7/samples.py',ROOT/'q7/prepare.py',ROOT/'artifacts/experiments/D01/signals.sqlite',ROOT/'d01_eval/replay.py']
    save('manifest.json',{str(p.relative_to(ROOT)):sha(p) for p in files if p.name!='manifest.json'})
if __name__=='__main__':run()
