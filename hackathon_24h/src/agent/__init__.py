"""Predictions are made at 11:00 KST. No price provider or broker is exposed to decision()."""
from src.strategies import candidates,analog,rule,valid,warnings
from src.training import fit,predict,vector
from src.simulation import example
from collections import defaultdict
import numpy as np

ARMS=('sector','momentum')
def make_menu(book):
    arms=candidates(book)
    first={a:next(iter(arms[a]),'') for a in ARMS}
    first['Q']=first['sector'] or first['momentum']
    pool=list(dict.fromkeys(arms['sector'][:3]+arms['momentum'][:4]))
    return first,pool

def decide(models,book,state,first,pool):
    scores={a:predict(models[a],state) for a in ARMS if first[a]}
    arm=max(scores,key=scores.get) if scores and max(scores.values())>0 else 'cash'
    selected=first.get(arm,'')
    def other(c):
        return next((b for b in pool if book[b]['g']!=book[c]['g'] and valid(book[b])),'') if c else ''
    def fixed(c):return rule(c,other(c),book)
    estimates={c:predict(models['stock'],vector(book[c],state)) for c in pool if len(book[c]['simids'])==24}
    def learned(c,use_tree=False):
        if c not in estimates:return ''
        choices=[b for b in (c,other(c)) if b]
        value={b:predict(models['stock'],vector(book[b],state),use_tree) for b in choices}
        return max(value,key=value.get) if max(value.values())>0 else ''
    q=first['Q']
    choices={**first,'T':fixed(q),'M':fixed(selected),'F':learned(q),'D':learned(selected),
             'Tree':learned(selected,True),'raw_strategy':selected,'cash':''}
    result=choices['D']
    action='HOLD' if not result else 'KEEP' if result==selected else 'SWITCH'
    return choices,dict(arm=arm,arm_forecasts=scores,stock_forecasts=estimates,base=selected,
                        alternative=other(selected),action=action,
                        reason='no positive arm' if not selected else 'insufficient evidence' if selected not in estimates
                        else 'nonpositive estimates' if not result else 'highest positive eligible forecast',
                        counter_risk=warnings(book[result]) if result else None)

def walk(m,first_day='20260102',until=None):
    samples=defaultdict(list);due=defaultdict(list);memory=[];plans=defaultdict(dict)
    books={};logs={};models={};checkpoints={};outcomes={};examples=[];decisions=[]
    begin=next(i for i,d in enumerate(m.days) if d>=first_day)
    for i in range(20,len(m.days) if until is None else until+1):
        day=m.days[i]
        for past in due.pop(i,[]):
            old=books[past];good=[];values={}
            for c,t in old.items():
                net,filled=example(m,past,c,t['p'])
                if net is not None:values[c]=net
                if filled:good.append(c)
            if good:
                memory.append((past,np.array([old[c]['path'] for c in good]),good,[values[c] for c in good]))
            prev=logs[past]
            for a in ARMS:
                c=prev['first'][a]
                if c in values:samples[a].append((past,prev['state'],values[c]))
            for c,v in values.items():
                if len(old[c]['simids'])==24:
                    samples['stock'].append((past,vector(old[c],prev['state']),v))
            outcomes[past]=values
        book,state=m.snapshot(i)
        first,pool=make_menu(book)
        books[i]={c:book[c] for c in pool}
        for c in pool:
            t=book[c];t.update(analog(i,t['path'],memory))
            assert all(j+1<i for j,_ in t['simids'])
            examples.append(dict(day=day,code=c,hour=t['r'],rvol=t['rv'],breadth=t['breadth'],
                                 wins=t['wins'],tail=t['tail'],known=' '.join(m.days[j+1] for j,b in t['simids'])))
        logs[i]=dict(state=state,first=first,pool=pool)
        due[i+2].append(i)
        if i<begin:continue
        if (i-begin)%20==0:
            models={a:fit(samples[a],i,a=='stock') for a in (*ARMS,'stock')}
            assert max(x['last_label'] for x in models.values())<=i-3
            checkpoints[day]=models
            version=day
        choices,evidence=decide(models,book,state,first,pool)
        for a,c in choices.items():plans[a][i]=c
        decisions.append(dict(day=day,model=version,**choices,**evidence))
        logs[i].update(evidence)
    return plans,books,logs,checkpoints,examples,decisions,outcomes
