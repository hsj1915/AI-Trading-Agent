"""A08 offline market-only features. Exclude book snapshots and recent stock-news lists."""
from collections import defaultdict, Counter
from collect import KST, U, digest
from ownership import ROOT,owned
from actions import load
import datetime as dt
import math
import numpy as np

EXTRA=['foreign_breadth','institution_breadth','headline_direction','headline_risk','notices_log','risk_notices_log']
FAST=['k200_rv5','k200_last15','k150_rv5','k150_last15']
POS=('급등','강세','상승','호재','반등','최고','흑자','상향','호실적','순매수')
NEG=('급락','약세','하락','악재','폭락','최저','적자','하향','쇼크','순매도')
RISK=('위기','우려','불안','위험','충격','관세','전쟁','제재','변동성','경고')
WARN=('정지','불성실','횡령','배임','관리종목','상장폐지','유상증자','투자경고','투자위험','소송')
FOLDERS=('feeds_A08','flows_A08','headlines_A08','bars_A08')

def folder(tag):
    if tag not in FOLDERS:raise ValueError(tag)
    return owned(ROOT/'data'/tag)

def number(v):
    return int(str(v).replace(',',''))

def keyword(t,words):
    return int(any(w in t for w in words))

def minute_pair(a,b):
    if set(a)!=set(range(0,60,5)) or set(b)!=set(range(0,60,15)):return None
    for t in b:
        if a[t][0]!=b[t][0] or a[t+10][1]!=b[t][1]:return None
    return [math.sqrt(sum(math.log(z/o)**2 for o,z in a.values())),b[45][1]/b[45][0]-1]

def feeds(days):
    flow=defaultdict(dict)
    notices={}
    heads={}
    bars=defaultdict(dict)
    meta=Counter()
    baskets=set()
    dates=set(days)
    for tag in FOLDERS:
        base=folder(tag)
        index=load(base/'manifest.json')
        if 'basket' in index:
            assert index['universe']==digest(U) and not baskets.intersection(index['basket'])
            baskets.update(index['basket'])
        for name,h in index['files'].items():
            p=owned(base/name,base)
            if digest(p)!=h:raise ValueError(name)
            obj=load(p)
            data=obj['data']
            if tag=='bars_A08':
                key=p.stem
                series=data['chart']['result'][0]
                values=series['indicators']['quote'][0]
                for j,t in enumerate(series['timestamp']):
                    stamp=dt.datetime.fromtimestamp(t,KST)
                    d=stamp.strftime('%Y%m%d')
                    if d not in dates:continue
                    meta[key]+=1
                    if stamp.hour!=10 or stamp.second:continue
                    o,z=values['open'][j],values['close'][j]
                    if o and z and min(o,z)>0 and values['volume'][j]:
                        bars[key].setdefault(d,{})[stamp.minute]=(o,z)
            elif tag=='headlines_A08':
                titles=list(data.values())
                n=len(titles)
                meta['archive_titles']+=n
                if n>=10:
                    heads[p.stem]=[sum(keyword(t,POS)-keyword(t,NEG) for t in titles)/n,
                                   sum(keyword(t,RISK) for t in titles)/n]
            elif name.startswith('flow_'):
                for r in data:
                    d=r['bizdate']
                    if d not in dates:continue
                    try:
                        a,b=number(r['foreignerPureBuyQuant']),number(r['organPureBuyQuant'])
                        if number(r['accumulatedTradingVolume'])<=0:continue
                    except (KeyError,ValueError):continue
                    assert r['itemCode'] not in flow[d]
                    flow[d][r['itemCode']]=(int(a>0),int(b>0))
            elif name.startswith('notice_'):
                for r in data:
                    d=r['datetime'][:10].replace('-','')
                    if d in dates or days[0]<=d<=days[-1]:
                        notices[r['disclosureId']]=(d,r['title'])
            elif name.startswith('book_'):
                meta['book_files']+=1
                meta['book_both_sides']+=int(bool(data.get('sellInfo') and data.get('buyInfos')))
            elif name.startswith('news_'):
                meta['recent_stock_titles']+=len(data)
    assert len(baskets)==279
    meta['flow_names']=len(set().union(*(set(v) for v in flow.values())))
    meta['flow_rows']=sum(map(len,flow.values()))
    meta['notice_ids']=len(notices)
    meta['archive_days']=len(heads)
    counts=defaultdict(Counter)
    for d,t in notices.values():
        counts[d]['all']+=1
        counts[d]['risk']+=keyword(t,WARN)
    daily={}
    for d in days:
        v=flow[d]
        daily[d]=dict(flow=np.mean(list(v.values()),axis=0).tolist() if len(v)>=100 else None,
                      n=len(v),news=heads.get(d),
                      events=[math.log1p(counts[d][k]) for k in ('all','risk')])
    fast={}
    for d in days:
        both=[minute_pair(bars[c+'_5m'].get(d,{}),bars[c+'_15m'].get(d,{})) for c in ('069500','229200')]
        if all(both):fast[d]=both[0]+both[1]
    meta['aligned_minutes']=len(fast)
    return daily,fast,dict(meta)

def available(days,i,daily):
    if i<2:return None
    yesterday=daily.get(days[i-1])
    older=daily.get(days[i-2])
    if not yesterday or not older or yesterday['flow'] is None or yesterday['news'] is None:return None
    return yesterday['flow']+yesterday['news']+older['events']
