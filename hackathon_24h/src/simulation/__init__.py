"""Single-slot replay. Cash and shares settle atomically at each simulated fill."""
from src.risk import size,validate

START=10_000_000

def fees(extra):
    return .0005+extra,.0025+extra

def order(amount,signal,bar):
    limit,requested=size(amount,signal)
    if not requested:return 0
    validate(amount,signal,limit,requested)
    op,_,volume=bar
    if not 0<op<=limit:return 0
    return min(requested,int(volume*.01))

def example(m,i,c,signal):
    """Training target, only usable after i+1. Missing closing fills are censored."""
    buy,sell=fees(0)
    bar=m.bar(i,c,12)
    qty=order(START,signal,bar)
    if not qty:return 0.,False
    p,z,_=bar
    left=qty;cash=0
    events=[(i+1,11)]
    if 0<z<=p*.95:events.insert(0,(i,14))
    for j,h in events:
        op,_,vol=m.bar(j,c,h)
        take=min(left,int(.01*vol)) if op>0 else 0
        cash+=take*op*(1-sell);left-=take
        if not left:break
    if left:return None,False
    return cash/(p*qty*(1+buy))-1,True

def simulate(m,plans,books,start,end,extra=0,stop=True,log=None,curve=None):
    # Inclusive end. No new positions on the last day.
    buy,sell=fees(extra)
    cash=peak=START; worst=turnover=exposure=0.
    q=buys=miss=partial=0; price=last=0.; held=''; halted=False; halt_day=''
    def mark(px):
        nonlocal last,worst,peak,halted,halt_day
        if px>0:last=px
        equity=cash+last*q*(1-sell)
        peak=max(peak,equity);worst=min(worst,equity/peak-1)
        if stop and worst<=-.10 and not halted:
            halted=True;halt_day=m.days[j]
        return equity
    def record(hour,code,side,p,count):
        if log is not None:
            log.append(dict(day=m.days[j],hour=hour,code=code,side=side,px=p,qty=count,cash=round(cash,3),remaining=q))
    def exit_at(h):
        nonlocal cash,q,partial,turnover
        p,_,v=m.bar(j,held,h)
        mark(p)
        n=min(q,int(.01*v)) if p>0 else 0
        cash+=p*n*(1-sell);turnover+=p*n;q-=n
        partial+=int(q>0)
        record(h,held,'sell' if n else 'pending',p,n)
        mark(p)
    for j in range(start,end+1):
        if q:
            mark(m.bar(j,held,9)[0])
            mark(m.bar(j,held,10)[1])
            exit_at(11)
        c=plans.get(j,'')
        if j<end and not q and not halted and c:
            signal=books[j][c]['p']
            bar=m.bar(j,c,12)
            q=order(cash,signal,bar)
            if q:
                price=bar[0];held=c;buys+=1;turnover+=q*price
                partial+=int(q<size(cash,signal)[1])
                cash-=q*price*(1+buy)
                record(12,c,'buy',price,q)
                mark(price)
                if mark(bar[1]) and 0<bar[1]<=.95*price:exit_at(14)
            else:
                miss+=1;record(12,c,'unfilled',bar[0],0)
        equity=mark(m.daily[held].get(m.days[j],(0,0,0))[1] if q else 0)
        exposure+=q*last/equity
        if curve is not None:curve.append(dict(day=m.days[j],nav=round(equity,3),qty=q,halted=halted))
    return dict(net=100*(equity/START-1),mdd=100*worst,buys=buys,miss=miss,partial=partial,
                residual=q,halt=halt_day,turnover=turnover/START,exposure=exposure/(end-start+1))
