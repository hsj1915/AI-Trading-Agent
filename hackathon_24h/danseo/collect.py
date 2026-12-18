"""Public originals. No external model or account access."""
from .guard import *
import urllib.request as u, urllib.parse as url, re, json, datetime as dt, time, hashlib, html
from concurrent.futures import ThreadPoolExecutor

def sha(b):return hashlib.sha256(b).hexdigest()

def clean(s):
    return ' '.join(html.unescape(re.sub('<[^>]+>',' ',s)).split())

def fetch(uri):
    time.sleep(.65)
    req=u.Request(uri,headers={'User-Agent':'Mozilla/5.0'})
    with u.urlopen(req,timeout=12) as r:
        if r.url.split('/')[2]!=uri.split('/')[2]:raise ValueError('host')
        return r.read().decode('utf8')

def store(uri,kind,s,date,body):
    if len(body)<80:raise ValueError('empty')
    b=body.encode()
    key=sha(uri.encode())[:16]
    now=dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).isoformat()
    row=dict(source_uri=uri,source_id=key,event_id=key,provider=kind,published_at=date,
             received_at=None,retrieved_at=now,timezone='Asia/Seoul',quality='reconstructed_date_only',
             version=sha(s.encode()),content_hash=sha(b),supersedes=None,
             rights='local_review_only',security_id=None,available_at=None)
    child(RAW,key+'.txt').write_bytes(b)
    print(kind,date,key,len(body),flush=True)
    return row

def kind():
    links=re.findall(r'https://kind.krx.co.kr/external/[^)]+\.htm',(ROOT/'docs/LLM_AGENT_RESEARCH.md').read_text('utf8'))
    for uri in links+(ROOT/'config/D01_sources.txt').read_text().splitlines():
        try:
            s=fetch(uri)
            body='\n'.join(' | '.join(clean(c) for c in re.findall(r'<td[^>]*>(.*?)</td>',r,re.S|re.I)) for r in re.findall(r'<tr[^>]*>(.*?)</tr>',s,re.S|re.I))
            yield store(uri,'KIND',s,''.join(uri.split('/')[4:7]),body)
        except Exception as exc:print('missing',uri,type(exc).__name__)

def news():
    seen=set()
    for month in ['11','12','10']:
        for i in range(1,5):
            try:s=fetch('https://news.samsung.com/kr/2026/'+month+('/page/'+str(i) if i>1 else ''))
            except Exception:continue
            for uri in re.findall('href="(https://news.samsung.com/kr/%[^"]+)',s):
                if uri in seen or '/삼성전자-' not in url.unquote(uri):continue
                seen.add(uri)
                try:
                    t=fetch(uri)
                    head,main=t.split('class="single_contents">',1)
                    day=re.findall(r'(2026/\d\d/\d\d)\s*</p>',head)[-1].replace('/','')
                    if not '20261020'<=day<='20261216':continue
                    body='\n'.join(clean(x) for x in re.findall(r'<(?:p|h[2-5])\b[^>]*>(.*?)</(?:p|h[2-5])>',main.split('</div>')[0],re.S) if clean(x))
                    if '삼성전자' not in body[:180]:continue
                    row=store(uri,'Samsung Newsroom',t,day,body)
                    row.update(security_id='005930')
                    yield row
                except Exception as exc:print('missing newsroom',type(exc).__name__)

if __name__=='__main__':
    guard()
    RAW.mkdir()
    with ThreadPoolExecutor(2) as pool:
        rows=sum(pool.map(lambda f:list(f()),[kind,news]),[])
    child(RAW,'manifest.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False),'utf8')
