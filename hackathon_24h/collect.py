"""A01 public data snapshot. Resume interrupted downloads, never overwrite a sealed run."""
from ownership import ROOT,check,owned
import concurrent.futures as cf, csv, datetime as dt, hashlib,json, re, time, threading
import urllib.request as web
from urllib.error import HTTPError
KST=dt.timezone(dt.timedelta(hours=9))
RAW=ROOT/'data/raw'
INDEX=ROOT/'data/manifests'
U=INDEX/'intraday_universe.csv'
lock=threading.Lock()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def get(file,url):
    p=owned(RAW/file)
    if p.exists():return json.loads(p.read_bytes())
    for i in range(3):
        try:
            time.sleep(.23+2*i)
            with web.urlopen(web.Request(url,headers={'User-Agent':'Mozilla/5.0'}),timeout=18) as r:
                raw=r.read()
            obj=json.loads(raw)
            if 'chart' in obj and not obj['chart'].get('result'):raise ValueError("no bars")
            p.write_bytes(raw)
            with lock, (INDEX/'sources.jsonl').open('a',encoding='utf8') as f:
                f.write(json.dumps(dict(file=file,source=url,received=dt.datetime.now(KST).isoformat(),hash=digest(p)))+'\n')
            return obj
        except Exception as e:
            if isinstance(e,HTTPError) and e.code in (404,400):break
            if isinstance(e,HTTPError) and e.code==429: time.sleep(15*(i+1))
            if i==2: print(file,str(e),flush=True)
    return None

def sector(g):
    url=f'https://www.wiseindex.com/Index/GetIndexComponets?ceil_yn=0&dt=20241230&sec_cd=G{g}'
    obj=get(f'g{g}.json',url)
    assert obj and dt.datetime.fromtimestamp(int(re.search(r'\d+',obj['info']['TRD_DT'])[0])/1000,KST).strftime('%Y%m%d')=='20241230',g
    return obj['list']
def quote(sym,period):
    url='https://query1.finance.yahoo.com/v8/finance/chart/'+sym+'?range=2y&interval='+period
    obj=get(sym+'_'+period+'.json',url)
    if obj:
        m=obj['chart']['result'][0]['meta']
        assert m['symbol']==sym and m['currency']=='KRW'
        if period=='1h':
            # Wrong exchange suffix can return daily quotes stamped at 09:00.
            times=obj['chart']['result'][0]['timestamp']
            return any(dt.datetime.fromtimestamp(t,KST).hour==10 for t in times)
        return True
    return False
def worker(row):
    for market in (['KS','KQ'] if row['rank']<120 else ['KQ','KS']):
        sym=row['code']+'.'+market
        if quote(sym,'1h'):
            row['symbol']=sym
            if quote(sym,'1d'):row['status']='ok'
            else:row['status']='missing_daily'
            return row
    return row
def main():
    check()
    if U.exists():raise SystemExit('Frozen universe already exists')
    with cf.ThreadPoolExecutor(4) as pool:
        items={r['CMP_CD']:r for rows in pool.map(sector,range(10,56,5)) for r in rows if re.fullmatch('[0-9]{6}',r['CMP_CD'])}
        chosen=[]
        for i,(c,v) in enumerate(sorted(items.items(),key=lambda z:(-z[1]['MKT_VAL'],z[0])),1):
            if i<=120 or 120<i<=360 and (i-121)%3==0 or 360<i<=1000 and (i-361)%8==0:
                chosen.append(dict(code=c,name=v['CMP_KOR'],sector=v['SEC_NM_KOR'],rank=i,band='L' if i<=120 else ('M' if i<=360 else 'S'),symbol='',status='missing'))
        print('source',len(items),'selected',len(chosen),flush=True)
        assert len(chosen)==280
        assert quote('069500.KS','1d')
        for i,row in enumerate(pool.map(worker,chosen)):
            if i%25==0: print(i,row['symbol'],row['status'],flush=True)
    ok=sum(r['status']=='ok' for r in chosen)
    print('available',ok)
    if ok<150:raise SystemExit("insufficient coverage")
    save(U,chosen)
    (INDEX/'intraday_hashes.json').write_text(json.dumps({p.name:digest(p) for p in [*RAW.glob('*.json'),U,INDEX/'sources.jsonl']},indent=2))
if __name__=='__main__':main()
