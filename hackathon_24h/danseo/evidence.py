import re, json, hashlib
from .guard import *
MAP={'31d472eb1002bb8e':('030200','KT IR'),'126796cfd8a6f41a':('071050','한국투자금융지주 IR팀'),
     '0dd6e5fa1a24ef6d':('012450','한화에어로스페이스의')}
def corrections(body):
    result=[]
    if '정정전 | 정정후' not in body:return result
    for line in body.split('정정전 | 정정후')[1].strip().splitlines():
        fields=line.split(' | ')
        if len(fields)!=3:break
        key,x,y=fields
        item=dict(field=key,before=x,after=y)
        if '계약금액' in key and all(re.fullmatch(r'\d{1,3}(,\d{3})+( 원)?',v) for v in [x,y]):
            a,b=[int(v.split()[0].replace(',','')) for v in [x,y]]
            item.update(delta_krw=b-a,change_pct=round((b/a-1)*100,3) if a else None)
        result.append(item)
    return result

def read_docs(days):
    result=[]
    for row in json.loads(child(RAW,'manifest.json').read_bytes()):
        key=row['source_id']
        b=child(RAW,key+'.txt').read_bytes()
        if row['content_hash']!=hashlib.sha256(b).hexdigest():raise ValueError('doc hash')
        body=b.decode()
        if key in MAP:
            code,issuer=MAP[key]
            if issuer not in body:raise ValueError('issuer')
            row['security_id']=code
        elif row['provider']=='Samsung Newsroom':
            if '삼성전자' not in body[:180]:raise ValueError('issuer')
        else:row['security_id']=None
        when=next((d for d in days if d>row['published_at']),None)
        row.update(body=body,diff=corrections(body),available_at=when)
        result.append(row)
    return result

def visible(rows,day):
    result={}
    seen=set()
    for row in sorted(rows,key=lambda r:(r['published_at'],r['source_id']),reverse=True):
        code=row['security_id']
        if not code or row['available_at']!=day or row['published_at']>=day:continue
        key=(code,row['content_hash'])
        if key in seen:continue
        seen.add(key)
        result.setdefault(code,[]).append(row)
    return result

def excerpt(row):
    body=row['body']
    if row['provider']=='KIND':
        parts=[l for l in body.splitlines() if any(x in l for x in ('실적내용','매출액 | 당해','영업이익 | 당해','정정사유','유보기한 |','체결계약명'))]
        body=' '.join(parts)
    text=re.sub(r'삼성전자|한국투자금융지주|한화에어로스페이스|\bKT\b','발행사',body)
    return re.sub(r'<\|.*?\|>','',text[:200]).replace('\n',' ')
