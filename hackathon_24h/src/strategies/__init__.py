import math
import numpy as np
def candidates(book):
    leaders={}; trend=[]
    for c,t in book.items():
        if t['r']<=0 or t['rv']<1:continue
        g=t['g']
        if t['n']>=4 and t['peer']>t['market']:
            leaders[g]=max(leaders.get(g,(0,'')),(t['amt'],c))
        if t['r5']>0:trend.append((t['r']*math.log1p(t['rv']),c))
    sector=sorted((c for a,c in leaders.values()),key=lambda c:(-book[c]['peer'],-book[c]['amt'],c))
    mom=[c for s,c in sorted(trend,reverse=True)]
    return {'sector':sector,'momentum':mom}

def analog(i,path,memory):
    # Each historical day contributes at most one trade, chosen before reading its outcome.
    nearest=[]
    for j,x,codes,labels in memory:
        if not 2<=i-j<=180:continue
        sim=x@path
        ix=int(sim.argmax())
        nearest.append((float(sim[ix]),j,codes[ix],labels[ix]))
    rows=sorted(nearest,reverse=True)[:24]
    net=[r[3] for r in rows]
    return dict(simids=[(j,c) for _,j,c,_ in rows],wins=sum(a>0 for a in net),
                tail=float(np.quantile(net,.10)) if net else 0,prior=float(np.mean(net)) if net else 0)
def warnings(t):
    return sum([t['r']>.05,t['breadth']<.4,t['wins']<=9,t['tail']<-.05])
def valid(t):
    return len(t['simids'])==24 and t['n']>=4 and t['breadth']>=.4 and t['r']<=.05 and t['wins']>=13
def rule(base,alt,book):
    if not base or len(book[base]['simids'])<24:return ''
    return base if warnings(book[base])<2 else alt
