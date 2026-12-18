import math
def tick(p):
    for ceiling,step in [(2000,1),(5000,5),(20000,10),(50000,50),(200000,100),(500000,500)]:
        if p<ceiling:return step
    return 1000
def size(equity,signal):
    cap=int(signal*1.02+1e-7)
    cap-=cap%tick(cap)
    return cap,math.floor(equity*.45/cap) if cap else 0
def validate(equity,signal,limit,qty,exposure=0,halt=False):
    cap,allowed=size(equity,signal)
    if halt or qty<=0 or qty>allowed or not 0<limit<=cap or limit%tick(limit) or exposure+qty*limit>equity*.90:
        raise ValueError("Order blocked")
