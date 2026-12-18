from .guard import *
from danseo.collect import fetch,clean,sha,url,re,dt
from concurrent.futures import ThreadPoolExecutor
import json
def save(uri,day,body,origin,s):
    if len(body)<100:return
    key=sha(uri.encode())[:16]
    p=owned(DATA/(key+'.json'))
    if p.exists():return
    row=dict(id=key,uri=uri,day=day,body=body,origin=origin,version=sha(s.encode()),body_hash=sha(body.encode()),
             retrieved=dt.datetime.now().astimezone().isoformat(),rights='local only',quality='retrospective date')
    p.write_text(json.dumps(row,ensure_ascii=False),'utf8')
def kind():
    for link in (ROOT/'config/D03_links.txt').read_text().splitlines():
        try:
            s=fetch(link)
            rows=[' | '.join(clean(c) for c in re.findall(r'<td[^>]*>(.*?)</td>',r,re.S|re.I)) for r in re.findall(r'<tr[^>]*>(.*?)</tr>',s,re.S|re.I)]
            save(link,''.join(link.split('/')[4:7]),'\n'.join(rows),'KIND',s)
        except Exception as e:print(type(e).__name__)
def press():
    seen=set()
    for month in ['09','08','07','06','05','04','03','02','01','10']:
        for page in ['','/page/2','/page/3']:
            try:s=fetch('https://news.samsung.com/kr/2026/'+month+page)
            except Exception:continue
            for uri in re.findall('href="(https://news.samsung.com/kr/%[^"]+)',s):
                if uri in seen or '/삼성전자-' not in url.unquote(uri):continue
                seen.add(uri)
                try:
                    t=fetch(uri)
                    head,main=t.split('class="single_contents">',1)
                    d=re.findall(r'(2026/\d\d/\d\d)\s*</p>',head)[-1].replace('/','')
                    if d>'20261029':continue
                    body='\n'.join(clean(x) for x in re.findall(r'<(?:p|h[2-5])\b[^>]*>(.*?)</(?:p|h[2-5])>',main.split('</div>')[0],re.S) if clean(x))
                    if '삼성전자' in body[:180]:save(uri,d,body,'Samsung',t)
                except Exception as e:print(type(e).__name__)
if __name__=='__main__':
    verify()
    with ThreadPoolExecutor(2) as pool:list(pool.map(lambda fn:fn(),[kind,press]))
    print(len(list(DATA.glob('*.json'))))
