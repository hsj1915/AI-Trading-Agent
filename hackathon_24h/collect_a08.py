"""Bounded snapshot of public Naver Finance metadata. No credentials, order calls or article bodies."""
from ownership import ROOT,check,owned
from collect import U,read,digest,KST
from concurrent.futures import ThreadPoolExecutor
import json, datetime as dt, time, threading, urllib.request, urllib.error, hashlib

DATA=ROOT/'data'/'feeds_A08'
BASE='https://m.stock.naver.com/api/'
stop=threading.Event()
def request(url):
    for attempt in range(3):
        if stop.is_set(): raise RuntimeError('paused')
        time.sleep(.43+attempt*3)
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=15) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429,403): stop.set()
            if e.code<500 or attempt==2: raise
        except OSError:
            if attempt==2: raise

def snapshot(folder,key,url,parse):
    p=owned(folder/(key+'.json'))
    if not p.exists():
        raw=request(url)
        result=dict(received=dt.datetime.now(KST).isoformat(),url=url,sha256=hashlib.sha256(raw).hexdigest(),data=parse(raw))
        with p.open('x',encoding='utf8') as f: json.dump(result,f,ensure_ascii=False)
    obj=json.loads(p.read_bytes())
    assert obj['url']==url
    return obj['data']

def news(raw):
    return [{k:a.get(k) for k in ('id','datetime','officeId','title')} for group in json.loads(raw) for a in group['items'][:1]]

def get(job):
    c,kind=job
    base=BASE+'stock/'+c+'/'
    n=0
    try:
        cursor='20261218'
        for page in range(1,13):
            if kind=='flow': url=base+'trend?pageSize=60&bizdate='+cursor
            if kind=='notice': url=base+'disclosure?pageSize=99&page='+str(page)
            if kind=='book': url=base+'askingPrice'
            if kind=='news': url=BASE+'news/stock/'+c+'?page=1&pageSize=60'
            key=f'{kind}_{c}_{page:02}'
            a=snapshot(DATA,key,url,news if kind=='news' else json.loads)
            if kind=='book':
                return [kind,c,int(bool(a.get('sellInfo') and a.get('buyInfos'))),'']
            n+=len(a)
            if not a or kind=='news': break
            assert all(r['itemCode']==c for r in a)
            if kind=='flow':
                prev=cursor
                cursor=min(r['bizdate'] for r in a)
                assert cursor<prev
                if cursor<='20241201' or len(a)<60:break
            elif min(r['datetime'][:10] for r in a)<'2024-12-01' or len(a)<99:break
        return [kind,c,n,'']
    except Exception as e:
        return [kind,c,n,str(e)[:100]]

def seal(folder,**extra):
    files={p.name:digest(owned(p)) for p in sorted(folder.glob('*.json'))}
    with owned(folder/'manifest.json').open('x',encoding='utf8') as f:
        json.dump(dict(files=files,**extra),f,indent=1)

if __name__=='__main__':
    check()
    owned(DATA).mkdir(exist_ok=True)
    if (DATA/'manifest.json').exists():raise FileExistsError('sealed')
    codes=[r['code'] for r in read(U) if r['status']=='ok']
    basket=codes[::4]
    tasks=[(c,k) for k in ('flow','notice','book','news') for c in (basket if k=='flow' else codes)]
    rows=[]
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(get,tasks):
            rows.append(row)
            if len(rows)%50==0:print(len(rows),row,flush=True)
    if stop.is_set():raise RuntimeError('source limit, resume later')
    errors=[r for r in rows if r[-1]]
    print('errors',len(errors),errors[:4],flush=True)
    seal(DATA,universe=digest(U),jobs=rows,basket=basket)
