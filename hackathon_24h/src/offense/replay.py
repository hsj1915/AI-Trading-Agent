"""A04 execution rules plus a pre-order, flat-equity drawdown cap and audit trail."""
from src.simulation import START, fees
from src.regime import sized_order
from src.offense import guard_weight

def simulate(m,plans,books,weights,start,end,extra=0,stop=True,log=None,curve=None,guard=False,audit=None):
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
            weight = guard_weight(weights[j],cash,peak) if guard else weights[j]
            if not 0 < weight <= weights[j]:
                raise ValueError("Unexpected active drawdown state")
            q,requested=sized_order(cash,signal,bar,weight)
            if audit is not None:
                audit.append(dict(day=m.days[j],code=c,peak=peak,cash=cash,initial=weights[j],
                                  target=weight,requested=requested,filled=q))
            if q:
                price=bar[0];held=c;buys+=1;turnover+=q*price
                partial+=int(q<requested)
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
