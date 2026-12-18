"""One page of closing stock headlines per market session, no article body."""
from collect_a08 import ROOT,check,owned,snapshot,seal,ThreadPoolExecutor,stop
import re,html
DATA=ROOT/'data'/'headlines_A08'

def extract(raw,d):
    s=raw.decode('utf8')
    assert f'data-selected-date="{d}"' in s
    rows={}
    for item in s.split('<li class="sa_item ')[1:]:
        item=item.split('</li>')[0]
        link=re.search(r'href="https://n.news.naver.com/mnews/article/(\d+/\d+)"',item)
        title=re.search(r'<strong class="sa_text_strong">(.*?)</strong>',item,re.S)
        dates=re.findall(r'<b>(\d{4}\.\d{2}\.\d{2})\.</b>',item)
        if link and title and (not dates or dates[0].replace('.','')==d):
            rows[link[1]]=html.unescape(re.sub('<[^>]+>','',title[1])).strip()
    if not rows:raise ValueError('empty')
    return rows

def download(day):
    url='https://news.naver.com/breakingnews/section/101/258?date='+day
    try:
        return day,len(snapshot(DATA,day,url,lambda raw:extract(raw,day))),''
    except Exception as e:
        return day,0,str(e)[:80]

if __name__=='__main__':
    check()
    from src.market_data import parse
    owned(DATA).mkdir(exist_ok=True)
    if (DATA/'manifest.json').exists():raise FileExistsError('sealed')
    with ThreadPoolExecutor(2) as pool:
        rows=[]
        for r in pool.map(download,sorted(parse('069500.KS','1d'))):
            rows.append(r)
            if len(rows)%50==0:print(len(rows),r,flush=True)
    if stop.is_set():raise RuntimeError('paused')
    errors=[r for r in rows if not r[1]]
    print('missing',len(errors),errors[:5],flush=True)
    if len(errors)>25:raise ValueError('check coverage')
    seal(DATA,jobs=rows)
