"""Long-only intraday replay. No sale can precede the triggering close."""
from src.minutes import clock
from src.regime import sized_order, CAP
from src.offense import guard_weight
from src.simulation import START, fees


def trade(day,slot,arm,item,dynamic,weight=CAP):
    return dict(day=day,slot=slot,arm=arm,code=item["code"],price=item["signal"],
                trail=item["trail"],dynamic=dynamic,weight=weight)


def replay(m,plan,start,end,extra=0.,guard=True,ledger=None,curve=None,solo=False):
    buy,sell=fees(extra)
    cash=peak=float(START)
    last=worst=turnover=0.
    entries=miss=partial=delayed=trails=zero=0
    exposure=0.
    halt=""
    pos=None
    occupied=False
    qty=0
    def mark(price):
        nonlocal last,worst,peak,halt
        if price>0:
            last=price
        nav=cash+qty*last*(1-sell)
        peak=max(peak,nav)
        worst=min(worst,nav/peak-1)
        if worst<=-.10 and not halt:
            halt=m.days[i]
        return nav
    def record(side,t,p,n,code,reason,weight):
        if ledger is not None:
            ledger.append(dict(day=m.days[i],time=clock(t),code=code,side=side,reason=reason,
                               price=float(p),qty=int(n),cash=round(float(cash),5),remaining=int(qty),
                               weight=weight))
    for i in range(start,end+1):
        for t in range(72):
            if pos is not None:
                op,_,_,close,vol=m.bar(i,pos["code"],t)
                mark(op)
                if t>=due or i>opened or trigger:
                    if not trigger:
                        trigger="timeout"
                    n=min(qty,int(.01*vol)) if op>0 else 0
                    turnover+=n*op
                    cash+=n*op*(1-sell)
                    qty-=n
                    record("sell" if n else "pending",t,op,n,pos["code"],trigger,0.)
                    partial+=int(n>0 and qty>0)
                    delayed+=int(qty>0)
                    mark(op)
                    if not qty:
                        pos=None
            # An existing position at signal time blocks the next order.
            proposal=plan.get((i,t-1))
            if proposal and not halt and pos is None and not occupied:
                w=proposal["weight"]
                if not 0<w<=CAP:
                    raise ValueError("Allocation outside bounds")
                limit=guard_weight(w,cash,peak) if guard else w
                op,_,_,close,vol=m.bar(i,proposal["code"],t)
                n,requested=sized_order(cash,proposal["price"],(op,close,vol),limit)
                if n:
                    cash-=n*op*(1+buy)
                    turnover+=n*op
                    pos=proposal
                    qty=n
                    opened=i
                    due=t+12
                    high=op
                    trigger=""
                    entries+=1
                    partial+=int(n<requested)
                    mark(op)
                else:
                    zero+=int(requested==0)
                    miss+=1
                record("buy" if n else "miss",t,op,n,proposal["code"],proposal["arm"],limit)
            occupied=pos is not None
            if occupied:
                mark(close)
                if pos["dynamic"] and close>0 and not trigger:
                    high=max(high,close)
                    if close<=high*(1-pos["trail"]):
                        trigger="trail"
                        trails+=1
            if solo and entries and not qty:
                break
        nav=mark(0)
        exposure+=qty*last/nav
        if curve is not None:
            curve.append(dict(day=m.days[i],nav=round(float(nav),5),qty=qty,halt=halt))
    return dict(net=float(100*(nav/START-1)),mdd=float(100*worst),buys=entries,miss=miss,
                partial=partial,delayed=delayed,trails=trails,zero_qty=zero,residual=qty,halt=halt,
                turnover=float(turnover/START),end_exposure=float(exposure/(end-start+1)))


def outcome(m,i,s,arm,dynamic):
    t=s["slot"]
    req=trade(s["day"],t,arm,s["items"][arm],dynamic)
    sim=replay(m,{(i,t):req},i,i,guard=False,solo=True)
    return None if sim["residual"] else sim["net"]
