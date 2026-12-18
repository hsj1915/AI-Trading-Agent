import numpy as np
FEATURES=['hour_median','breadth','dispersion','volatility','trend','log_volume']
EXTRA=['return','relative_volume','trend5','sd','peers','peer_return','win_fraction','p10','similar_mean']

def vector(t,state):
    return state+[t['r'],np.log(t['rv']),t['r5'],t['vol'],t['breadth'],t['peer'],t['wins']/24,t['tail'],t['prior']]

def tree(x,y,depth=0):
    leaf={'v':float(y.mean())}
    if depth>=2 or len(y)<50:return leaf
    best=None
    for j in range(x.shape[1]):
        for cut in np.quantile(x[:,j],[.25,.5,.75]):
            left=x[:,j]<=cut
            if min(left.sum(),(~left).sum())<25:continue
            loss=sum(y[k].var()*k.sum() for k in (left,~left))
            if best is None or loss<best[0]:best=loss,j,float(cut),left
    if best is None:return leaf
    loss,j,cut,k=best
    return dict(j=j,cut=cut,l=tree(x[k],y[k],depth+1),r=tree(x[~k],y[~k],depth+1))

def fit(samples,today,trees=False):
    rows=[r for r in samples if r[0]+1<=today-3]
    assert len(rows)>=40,'too few mature samples'
    x=np.asarray([r[1] for r in rows]);y=np.array([r[2] for r in rows])
    mean=x.mean(axis=0);sd=np.maximum(x.std(axis=0),1e-8)
    a=(x-mean)/sd
    w=np.linalg.solve(a.T@a+30*np.eye(a.shape[1]),a.T@(y-y.mean()))
    return dict(n=len(y),last_label=max(r[0] for r in rows)+1,mean=mean.tolist(),sd=sd.tolist(),
                bias=float(y.mean()),w=w.tolist(),tree=tree(a,y) if trees else None)
def predict(model,x,use_tree=False):
    a=(np.asarray(x)-model['mean'])/model['sd']
    if use_tree:
        node=model['tree']
        while 'v' not in node:node=node['l'] if a[node['j']]<=node['cut'] else node['r']
        return node['v']
    return float(a@model['w']+model['bias'])
