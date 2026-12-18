"""One position. Price prints at the open, decisions use only completed bars."""
from src.simulation import START,fees
from src.regime import sized_order
from src.offense import guard_weight
from src.drawdown08 import HourlyRisk

class Tape(HourlyRisk):
    def __init__(self,m):
        super().__init__(m)
        self.opens={}
        self.cache={}

    def bar(self,j,c,h):
        key=(j,c,h)
        if key not in self.cache:
            d=self.m.days[j]
            # Use A08 liquidity/staleness checks on the completed reference hour only.
            reference=10 if h in (11,12) else 13
            v=self.m.bar(j,c,reference)[2]
            # Extract open independently of same-hour volume, H/L and close availability.
            if c not in self.opens:
                from collect import RAW,KST
                from actions import load
                import datetime as dt,math
                raw=load(RAW/(self.m.rows[c]['symbol']+'_1h.json'))['chart']['result'][0]
                data=self.opens[c]={}
                for t,p in zip(raw['timestamp'],raw['indicators']['quote'][0]['open'],strict=True):
                    ts=dt.datetime.fromtimestamp(t,KST)
                    if p and p>0 and math.isfinite(p) and not ts.minute:
                        data[ts.strftime('%Y%m%d'),ts.hour]=p
            self.cache[key]=(self.opens[c].get((d,h),0.),self.m.bar(j,c,h)[1],v)
        return self.cache[key]

def outcome(tape,i,code,signal):
    buy,sell=fees(0)
    p,z,v=tape.bar(i,code,12)
    n,_=sized_order(START,signal,(p,0,v),.45)
    if not n:return 0.
    left=n
    pnl=-n*p*(1+buy)
    exits=[(i+1,11)]
    if 0<z<=p*.95:exits.insert(0,(i,14))
    for j,h in exits:
        price,_,vol=tape.bar(j,code,h)
        filled=min(left,int(vol*.01)) if price else 0
        left-=filled
        pnl+=filled*price*(1-sell)
        if not left:return 100*pnl/START
    return None

def play(tape,plan,books,start,end,extra=0.,log=None,curve=None):
    m=tape.m
    buy,sell=fees(extra)
    cash=peak=float(START)
    worst=last=turn=allocation=0.
    count=buys=miss=partials=missing=0
    held=halt=''
    def mark(p):
        nonlocal peak,last,worst,halt
        if p>0:last=p
        nav=cash+count*last*(1-sell)
        peak=max(nav,peak)
        worst=max(worst,100*(1-nav/peak))
        if worst>=10-1e-10 and not halt:halt=day
        return nav
    def record(side,h,c,p,n):
        if log is not None:
            log.append(dict(day=day,hour=h,side=side,code=c,px=p,qty=n,remaining=count,cash=cash))
    def exit_at(h):
        nonlocal cash,count,partials,turn
        p,_,v=tape.bar(i,held,h)
        mark(p)
        n=min(count,int(.01*v)) if p else 0
        count-=n
        cash+=p*n*(1-sell)
        turn+=p*n
        partials+=int(count>0)
        record('sell' if n else 'pending',h,held,p,n)
        mark(p)
    def hour(h):
        nonlocal missing
        bar=tape.bars_for(held).get((day,h))
        if not bar:
            missing+=1
            return
        for value in bar:mark(value)
    for i in range(start,end+1):
        day=m.days[i]
        if count:
            hour(9)
            hour(10)
            exit_at(11)
            if count:hour(11)
        c=plan.get(i,'')
        entered=False
        if i<end and c and not count and not halt:
            p,z,v=tape.bar(i,c,12)
            cap=guard_weight(.45,cash,peak)
            n,request=sized_order(cash,books[i][c]['p'],(p,0,v),cap)
            if n:
                assert p*n<=cash*cap+1e-6
                count=n
                cash-=n*p*(1+buy)
                turn+=n*p
                held=c
                entered=True
                buys+=1
                partials+=int(n<request)
                mark(p)
            else:miss+=1
            record('buy' if n else 'unfilled',12,c,p,n)
        if count:
            hour(12)
            hour(13)
            if entered and 0<z<=p*.95:exit_at(14)
            if count:
                hour(14)
                hour(15)
        px=m.daily[held].get(day,(0,0,0))[1] if count else 0
        nav=mark(px)
        assert cash>=-1e-5 and count>=0
        allocation+=count*last/nav
        if curve is not None:
            curve.append(dict(day=day,equity=nav,peak=peak,mdd=worst,remaining=count,halt=halt))
    return dict(net=100*(nav/START-1),mdd=worst,buys=buys,miss=miss,partial=partials,
                missing=missing,halt=halt,turnover=turn/START,exposure=allocation/(end-start+1),residual=count)
