"""D06: reconcile table facts before the same 9B decision, without modifying D05."""
import re
from decimal import Decimal
from fusion.pipeline import D,OUT,guard,seal,owned,sha,read,documents,enrich,infer,hashlib,json,ROOT
from danseo.evidence import excerpt
DEST=D/'D06'

def reconcile(text,label):
    compact=re.sub(r'\s+','',text)
    number=r'([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)'
    m=re.search(r'매출액\|당해실적\|'+number+r'\|'+number+r'\|',compact)
    if m:
        now,prev=(Decimal(x.replace(',','')) for x in m.groups())
        return '전기 대비 매출 '+('증가' if now>prev else '감소' if now<prev else '동일')
    if '정정사유' in compact and re.search('공시유보기한(연장|변경|단축)',compact):
        if re.search(r'(계약금액|계약액)(증가|감소|변경)',compact):return '복합 정정, 확인 필요'
        return '공시 유보 기한 변경'
    if '당해실적' in compact:return '매출 변화 불명확'
    return label

def setup(dest=DEST):
    guard('judge')
    if owned(dest)!=D/'D06':raise ValueError('destination')
    dest.mkdir(exist_ok=True)
    for p in dest.iterdir():owned(p)
    seal()
    files=[OUT/'reader.json',OUT/'decisions.jsonl',ROOT/'fusion/verified.py',OUT/'freeze.json']
    save('freeze.json',{p.name:sha(p) for p in files})

def save(name,data):
    path=owned(DEST/name,DEST)
    if path.exists():assert read(path)==data
    else:
        with path.open('x',encoding='utf8') as f:json.dump(data,f,ensure_ascii=False,allow_nan=False)

def verified():
    data=read(OUT/'reader.json')
    tags={}
    for day,code,row in documents():
        item=data[day+'/'+code]
        assert item['source']==row['source_id']
        body=excerpt(row)
        original=item['label']
        if row['provider']=='KIND':
            item.update(raw=original,label=reconcile(body,original))
        tags.setdefault(day,[]).append((body,item['label']))
    save('reader.json',data)
    return tags

def judge():
    from q7eval.fp32 import stable
    from q7eval.triangular import install
    import q9.device as device
    device.install=install
    torch,tok,net=stable()
    net.eval()
    labels=verified()
    inputs=read(D/'D03/inputs.json')
    previous={x['id']:x for x in map(json.loads,(OUT/'decisions.jsonl').read_text('utf8').splitlines())}
    records=[]
    def decide(key):
        x=inputs[key]
        prompt=enrich(x,labels.get(key[:8],[]))
        h=hashlib.sha256((prompt+x['choices']).encode()).hexdigest()
        old=previous.get(key,{})
        reuse=old.get('input')==h
        res=old if reuse else infer(torch,tok,net,prompt,x['choices'],True)
        assert res['answer'] in x['choices']
        records.append(dict(res,id=key,input=h,cached=reuse))
        return res['answer']
    for d in sorted({k[:8] for k in inputs}):
        decide(d+'/24/1')
        for slot in ('24','30'):
            key=d+'/'+slot+'/'
            ans=decide(key+'0')
            if ans=='W':continue
            sell=key+inputs[key+'0']['options'][ans]
            if sell in inputs:decide(sell)
            break
    save('decisions.json',records)
    print('Recomputed',sum(not x['cached'] for x in records))

if __name__=='__main__':
    setup()
    from q7.device import exclusive
    with exclusive():judge()
