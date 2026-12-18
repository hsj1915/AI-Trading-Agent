"""Offline fault harness only. No broker credentials, URLs or network calls."""
import sqlite3,math,re,hashlib

class Orders:
    def __init__(self,db):
        self.db=db
        db.execute('CREATE TABLE IF NOT EXISTS pending (k TEXT PRIMARY KEY, ticker TEXT, qty INTEGER, fill INTEGER, state TEXT)')
    def request(self,key,ticker,qty,*,clock,expires,verified,stale=False,halt=False,token=True,other=False):
        if (not token or other or halt or stale or not verified or clock>=expires or
            type(qty)!=int or qty<=0 or not re.fullmatch(r'\d{6}',ticker)):return False
        with self.db:
            n=self.db.execute("""insert or ignore into pending select ?,?,?,0,'pending'
                where not exists (select 1 from pending where state not in ('cancelled','done'))""",
                              (key,ticker,qty)).rowcount
        return n==1
    def update(self,key,fill,state):
        if state not in ('pending','unknown','cancel_requested','cancelled','done') or type(fill)!=int:return False
        with self.db:
            row=self.db.execute('select qty,fill,state from pending where k=?',(key,)).fetchone()
            if not row or row[2] in ('cancelled','done') or not row[1]<=fill<=row[0]:return False
            if fill==row[0]:state='done'
            elif state=='done':return False
            self.db.execute('update pending set fill=?,state=? where k=?',(fill,state,key))
            return True

def validated_excerpt(row,start,end,text):
    b=row['body']
    return (type(start)==type(end)==int and 0<=start<end<=len(b)
            and hashlib.sha256(b.encode()).hexdigest()==row['content_hash'] and text==b[start:end])

def asof(rows,clock,issuer):
    history={}
    for x in sorted(rows,key=lambda z:z['available']):
        if x['available']>clock or x['issuer']!=issuer:continue
        if x['supersedes'] and x['supersedes']!=history.get(x['event'],{}).get('version'):continue
        history[x['event']]=x
    return {k:v for k,v in history.items() if not v['cancelled']}

def valid_intent(decision,now,position,tape,universe):
    if decision.get('expiry',0)<=now or decision.get('asof',now+1)>now:return False
    a=decision.get('action')
    if a not in (['HOLD','SELL'] if position else ['BUY','WAIT']):return False
    c=decision.get('code')
    if position and c!=position:return False
    if c not in universe:return False
    if not math.isfinite(tape.get(c,0)) or tape.get(c,0)<=0:return False
    return decision.get('observed')==tape[c]
