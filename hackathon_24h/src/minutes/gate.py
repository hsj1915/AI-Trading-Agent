"""Learn market regimes and their strategy payoffs using mature dates only."""
from collections import defaultdict
import numpy as np
from src.minutes import ARMS, CUT, SLOTS, snapshot
from src.minutes.execution import outcome,trade
from src.regime import CAP,BUDGET

POLICIES=tuple(a+"_"+exit_type for a in ARMS for exit_type in ("T","D"))+(
    "GLOBAL","GATE","SAME_TIME","AI")
NAMES=("weak","mid","strong")


def kmeans(x):
    mean=x.mean(0)
    sd=np.maximum(x.std(0),1e-8)
    z=(x-mean)/sd
    order=np.argsort(z[:,0],kind="stable")
    centers=z[order[np.rint(np.array([.15,.50,.85])*(len(x)-1)).astype(int)]].copy()
    def assign():
        return ((z[:,None,:]-centers)**2).sum(axis=2).argmin(axis=1)
    for _ in range(30):
        groups=assign()
        new=np.stack([z[groups==k].mean(0) if np.any(groups==k) else centers[k] for k in range(3)])
        if np.array_equal(new,centers):
            break
        centers=new
    centers=centers[np.argsort(centers[:,0])]
    groups=assign()
    return dict(mean=mean.tolist(),sd=sd.tolist(),centers=centers.tolist(),
                counts=np.bincount(groups,minlength=3).tolist()),groups


def fit(history,today):
    records=[(i,x,y) for i,x,y in history if i<=today-3 and x is not None]
    if len(records)<30:
        raise ValueError("Too few fitting snapshots")
    model,groups=kmeans(np.asarray([x for _,x,_ in records]))
    model.update(n=len(records),last=max(j for j,_,_ in records),values={})
    for arm in ARMS:
        for kind in ("T","D"):
            name=arm+"_"+kind
            vals=np.array([y.get(name,np.nan) for _,_,y in records],dtype=float)
            mask=np.isfinite(vals)
            if mask.sum()<20:
                continue
            base=float(vals[mask].mean())
            downside=np.maximum(-vals,0)
            loss=float(downside[mask].mean())
            estimates={}
            for k,label in enumerate(NAMES):
                subset=mask & (groups==k)
                n=int(subset.sum())
                estimates[label]=dict(n=n,net=float((vals[subset].sum()+12*base)/(n+12)),
                                      loss=float((downside[subset].sum()+12*loss)/(n+12)))
            model["values"][name]=dict(n=int(mask.sum()),net=base,loss=loss,by_state=estimates)
    return model


def activate(model,state,available):
    if set(available)!=set(ARMS) or any(type(v) is not bool for v in available.values()):
        raise ValueError("Only Boolean availability flags allowed")
    if state is None or not np.isfinite(state).all():
        return dict(regime="missing",arm="",global_arm="",weight=0.,estimates={})
    z=(np.asarray(state)-model["mean"])/model["sd"]
    k=int(((np.asarray(model["centers"])-z)**2).sum(axis=1).argmin())
    group=NAMES[k]
    estimates={}
    for arm in ARMS:
        fit=model["values"].get(arm+"_D")
        if fit and available[arm]:
            estimates[arm]=dict(**fit["by_state"][group],global_net=fit["net"])
    def best(field):
        return max((a for a,v in estimates.items() if v[field]>0),
                   key=lambda a:estimates[a][field],default="")
    arm=best("net")
    w=CAP*min(1.,BUDGET/max(BUDGET,estimates[arm]["loss"])) if arm else 0.
    return dict(regime=group,arm=arm,global_arm=best("global_net"),weight=w,estimates=estimates)


def roll(m,until=None):
    cut=m.days.index(CUT)
    folds,trace,history={},[],[]
    plans={p:{} for p in POLICIES}
    snapshots={}
    for i,day in enumerate(m.days):
        if until is not None and i>until[0]:
            break
        # Even when recomputing the historical training observations, never request
        # the outcome of a current/future trade or a trade in the two-day embargo.
        j=i-3
        if j in snapshots:
            for s in snapshots[j]:
                y={}
                for a in s["items"]:
                    for kind in ("T","D"):
                        y[a+"_"+kind]=outcome(m,j,s,a,kind=="D")
                history.append((j,s["state"],y))
        if i>=cut and (i-cut)%5==0:
            version=day
            model=folds[version]=fit(history,i)
        snapshots[i]=[]
        for slot in SLOTS:
            if until is not None and (i,slot)>until:
                break
            s=snapshot(m,i,slot)
            snapshots[i].append(s)
            if i<cut:
                continue
            flags={a:a in s["items"] for a in ARMS}
            choice=activate(model,s["state"],flags)
            trace.append(dict(**s,model=version,**choice))
            def schedule(name,arm,dynamic,w=CAP):
                if arm:
                    plans[name][i,slot]=trade(day,slot,arm,s["items"][arm],dynamic,w)
            for a in s["items"]:
                schedule(a+"_T",a,False)
                schedule(a+"_D",a,True)
            schedule("GLOBAL",choice["global_arm"],True)
            schedule("GATE",choice["arm"],True)
            schedule("SAME_TIME",choice["arm"],False,choice["weight"])
            schedule("AI",choice["arm"],True,choice["weight"])
    return folds,trace,plans
