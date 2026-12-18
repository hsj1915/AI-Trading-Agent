"""Build the private, read-only review from the sealed replay."""
from d01_eval.report import *
from src.minutes import clock
from collect import read,U
from .verify import audit,save

def make(rows,report,runs):
    days=sorted(d for d in rows if d.isdigit())
    names={x['code']:x['name'] for x in read(U)}
    scene={}
    for j,d in enumerate(days):
        day=scene[d]={}
        x=rows[d]
        news=visible(rows['docs'],d)
        day['docs']=[dict(company=names[c],origin=r['provider'],uri=r['source_uri'],date=r['published_at']) for c in x['plan']['codes'] for r in news.get(c,[])[:1]]
        day['choices']=[]
        for c in x['plan']['codes']:
            v=x['F']['24'][c]
            day['choices'].append([names[c],v['price'],v['x'][0]*100,v['rv'],v['prob']])
        day['arms']={}
        for arm in ARMS+['Q','A09']:
            tx=next((t for t in runs[arm]['trades'] if t['day']==d),None)
            events=[]
            for s in [24,30,36]:
                r=rows.get(f'{d}/{arm}/{s}')
                if r and 'action' in r:events.append([clock(s),r['action'],names[r['code']],r['ref'],r['risk'],r['delay']])
            day['arms'][arm]=dict(events=events,tx=[clock(tx['slot']),names[tx['code']],tx['entry'],tx['qty'],clock(tx['exit_slot']),tx['exit_price'],tx['pending'],tx['pnl']] if tx else None,ret=runs[arm]['days'][j]['ret']*100)
    values=json.dumps(dict(days=scene,stats=report['stats']),ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    page=owned(ROOT/'d02_checks/view.template').read_text('utf8').replace('__DATA__',values)
    dest=child(OUT,'review.html')
    if dest.exists():assert dest.read_text('utf8')==page
    else:dest.write_text(page,'utf8')
if __name__=='__main__':
    guard()
    with connect() as db:rows={k:json.loads(v) for k,v in db.execute('select * from records')}
    make(rows,load(child(OUT,'report.json')),load(child(OUT,'accounts.json')))
