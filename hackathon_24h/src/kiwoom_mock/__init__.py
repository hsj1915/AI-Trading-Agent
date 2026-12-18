"""Kiwoom mock-only data connector and offline-only order outbox."""
import json, re, time, urllib.request, os
from src.risk import validate
MOCK='https://mockapi.kiwoom.com'
class RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):raise PermissionError('redirect blocked')

class MockData:
    """Reads only, with a user-supplied mock bearer token; disabled in the experiment."""
    def __init__(self):
        self.last=0.
    def request(self,code,kind,day=None):
        if not re.fullmatch('[0-9]{6}',code):raise ValueError('code')
        tr,path,params={
            'info':('ka10001','/api/dostk/stkinfo',{}),
            'daily':('ka10081','/api/dostk/chart',dict(base_dt=day,upd_stkpc_tp='0')),
            'hour':('ka10080','/api/dostk/chart',dict(tic_scope='60',upd_stkpc_tp='0'))
        }[kind]
        if kind=='daily' and not re.fullmatch('[0-9]{8}',day or ''):raise ValueError('date')
        token=os.environ.get('KIWOOM_MOCK_TOKEN')
        if not token:raise PermissionError('missing mock credential')
        time.sleep(max(0,.4-(time.monotonic()-self.last)))
        self.last=time.monotonic()
        req=urllib.request.Request(MOCK+path,json.dumps(dict(stk_cd=code,**params)).encode(),
            {'api-id':tr,'Content-Type':'application/json;charset=UTF-8','authorization':'Bearer '+token})
        with urllib.request.build_opener(RejectRedirect).open(req,timeout=4) as r:
            payload=json.load(r)
            if str(payload.get('return_code'))!='0':raise ValueError('mock data rejected')
            return payload, r.headers.get('cont-yn')=='Y'

def order_packet(code,qty,price=None):
    """Preview only. No function accepts an order URL or transmits this packet."""
    if not re.fullmatch('[0-9]{6}',code) or type(qty)!=int or qty<1:raise ValueError('invalid')
    return dict(host=MOCK,endpoint='/api/dostk/ordr',api_id='kt10000' if price else 'kt10001',
                body=dict(dmst_stex_tp='KRX',stk_cd=code,ord_qty=str(qty),
                          ord_uv=str(price or ''),trde_tp='0' if price else '3',cond_uv=''))

class Outbox:
    """One-slot simulated orders. Persist ids before returning previews. No POST."""
    def __init__(self,db):
        self.db=db
        self.db.execute('CREATE TABLE IF NOT EXISTS orders(id TEXT PRIMARY KEY, packet TEXT)')
    def enqueue(self,day,proposal,eligible,signal,qty,limit,equity,*,age=0,latency=0,halted=False,pending=False):
        if not isinstance(proposal,dict) or proposal.get('action') not in ('KEEP','SWITCH'):return None
        code=proposal.get('code')
        if not isinstance(code,str) or code not in eligible or not proposal.get('evidence'):return None
        if not (0<=age<=60 and 0<=latency<=5) or halted or pending:return None
        validate(equity,signal,limit,qty)
        packet=order_packet(code,qty,limit)
        with self.db:
            changed=self.db.execute('INSERT OR IGNORE INTO orders VALUES (?,?)',(str(day),json.dumps(packet))).rowcount
        return packet if changed else None

def review(available,query,respond):
    """G: read-only interface for an organizer-provided LLM. No external client configured."""
    hold={'action':'HOLD'}
    if not available or respond is None:return hold
    try:
        alias={f'c{i}':c for i,c in enumerate(available)}
        facts={key:query(c) for key,c in alias.items()}
        if any(not f for f in facts.values()):return hold
        # Explicit allowlist: no identities, post-trade fields, dates or account state.
        view={a:{k:float(t[k]) for k in ('r','rv','wins','tail','breadth')} for a,t in facts.items()}
        before=time.monotonic()
        r=respond(view)
        if time.monotonic()-before>5 or not isinstance(r,dict):return hold
        if r.get('action') not in ('KEEP','SWITCH') or not r.get('counter') or not r.get('evidence'):return hold
        code=alias[r['id']]
        if (code==available[0])!=(r['action']=='KEEP'):return hold
        return dict(code=code,action=r['action'],evidence=r['evidence'],counter=r['counter'])
    except (TimeoutError,ConnectionError,KeyError,TypeError,ValueError,OSError):return hold
