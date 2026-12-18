"""D01 independent accounts. Volumes confirm fills ex post, never size them."""
import math, random
import numpy as np
from danseo.decision import ARMS
START=10_000_000

def signal(rows,d,arm):
    x=rows[d]
    p=x['plan']
    f=x['F']['24']
    codes=p['codes']
    if arm in ARMS:
        for s in (24,30):
            r=rows.get(f'{d}/{arm}/{s}',{})
            if r.get('decision_source')!='llm':return None
            if r['action']=='BUY':
                c=r['code']
                assert c in x['F'][str(s)] and c==codes[ord(r['alias'])-65]
                second=rows.get(f'{d}/{arm}/{s+6}',{})
                sell=second.get('action')=='SELL' and second.get('code')==c and second.get('decision_source')=='llm'
                return c,s,sell
            if r['action']!='WAIT':break
        return None
    if arm=='ML':
        c=max((c for c in codes if f[c]['prob'] is not None),key=lambda c:f[c]['prob'],default='')
    elif arm.startswith('RANDOM'):c=random.Random(d+arm).choice(codes) if codes else ''
    else:c=p.get(arm,'')
    if c in codes:return c,24,False

def size(nav,price,volume,buy,sell):
    if min(nav,price,volume)<=0:return 0
    return math.floor(min(nav*.2/(price*(1+buy)),nav*.005/price/(.03+buy+sell),volume*.01,nav/(price*(1+buy))))

def account(m,rows,arm,stress=False,exit_mode='policy',skip=None,entry_mode='chosen'):
    buy,sell=(.0015,.0035) if stress else (.0005,.0025)
    cash=peak=START
    mdd=0.
    halted=False
    pos=None
    days=[]
    trades=[]
    rejects=[]
    def mark(price):
        nonlocal peak,mdd,halted
        val=cash+(pos['qty']*price if pos else 0)
        peak=max(peak,val)
        dd=1-val/peak
        mdd=max(mdd,dd)
        halted=halted or dd>=.08
        return val
    for i,d in enumerate(m.days):
        if d not in rows:continue
        opening=days[-1]['nav'] if days else START
        intent=signal(rows,d,arm)
        if d==skip or pos or halted:intent=None
        if intent and entry_mode=='immediate':intent=(intent[0],24,False)
        exposure=0
        for s in range(72):
            if not pos and (not intent or s!=intent[1]+1):continue
            code=pos['code'] if pos else intent[0]
            op,hi,lo,close,vol=map(float,m.bar(i,code,s))
            if not pos:
                obs=rows[d]['F'][str(s-1)].get(code)
                if not obs or not op or not vol or op>obs['price']*1.02 or halted or cash<=opening*.98:
                    rejects.append([d,s,code,'blocked or no fill'])
                    continue
                qty=size(cash,op,obs['volume'],buy,sell)
                if not qty:
                    rejects.append([d,s,code,'size'])
                    continue
                cost=qty*op*(1+buy)
                cash-=cost
                pos=dict(day=d,code=code,slot=s,entry=op,qty=qty,cost=cost,high=op,mark=op,
                         voluntary=intent[2],pending=None)
                intent=None
            if pos['day']!=d:pos['pending']='carry'
            elapsed=s-pos['slot']
            if not pos['pending']:
                if elapsed>=12:pos['pending']='deadline'
                elif elapsed>=6 and exit_mode=='30':pos['pending']='fixed30'
                elif elapsed>=6 and pos['voluntary'] and exit_mode=='policy':pos['pending']='llm'
            if not op or not vol:continue
            mark(op)
            if pos['pending']:
                proceeds=pos['qty']*op*(1-sell)
                cash+=proceeds
                trades.append(dict(**pos,exit_day=d,exit_slot=s,exit_price=op,pnl=proceeds-pos['cost']))
                pos=None
                mark(0)
                continue
            mark(hi)
            mark(lo)
            nav=mark(close)
            exposure+=pos['qty']*close/nav
            pos['mark']=close
            pos['high']=max(pos['high'],close)
            if mdd>=.10:pos['pending']='emergency'
            elif close<=.97*pos['entry']:pos['pending']='stop'
            elif exit_mode=='trail' and close<=.985*pos['high']:pos['pending']='trail'
        nav=mark(pos['mark'] if pos else 0)
        days.append(dict(day=d,nav=nav,ret=nav/opening-1,exposure=exposure/72,dd=mdd))
    return dict(days=days,trades=trades,rejects=rejects,open=pos,mdd=mdd,net=nav/START-1)

def windows(v,k=9):
    z=np.cumprod(np.concatenate([np.ones((*v.shape[:-1],1)),1+v],axis=-1),axis=-1)
    return (z[...,k:]/z[...,:-k]-1)*100

def returns(r):return np.array([d['ret'] for d in r['days']])

def summary(r):
    x=returns(r)
    w=windows(x)
    return dict(m5=np.median(windows(x,5)),m9=np.median(w),m10=np.median(windows(x,10)),
                low=np.quantile(w,.1),mean=w.mean(),win=(w>0).mean()*100,nonoverlap=np.median(w[::9]),
                net=100*r['net'],mdd=100*r['mdd'],count=len(r['trades']),rejected=len(r['rejects']),
                turnover=sum(t['cost']+t['qty']*t['exit_price'] for t in r['trades'])/START,
                exposure=np.mean([d['exposure'] for d in r['days']])*100,
                idle=100*np.mean([d['exposure']==0 for d in r['days']]))
def paired(runs,weights):
    n=len(returns(runs['L11']))
    ids=(np.random.default_rng(1915).integers(n,size=(2000,math.ceil(n/9),1))+np.arange(9)).reshape(2000,-1)[:,:n]%n
    def diff(idx):
        return sum(w*np.median(windows(returns(runs[k])[idx]),axis=-1) for k,w in weights.items())
    return [diff(slice(None)),*np.quantile(diff(ids),[.025,.975])]
