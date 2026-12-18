"""Public Korean ETF bars, sealed separately from the earlier A06 stock archive."""
from ownership import ROOT,check,owned
from collect_a08 import snapshot,seal
from collect import KST
import datetime as dt,json
DATA=ROOT/'data'/'bars_A08'

def get(code,interval):
    url=f'https://query1.finance.yahoo.com/v8/finance/chart/{code}.KS?range=60d&interval={interval}'
    a=snapshot(DATA,code+'_'+interval,url,json.loads)['chart']['result'][0]
    assert a['meta']['symbol']==code+'.KS' and a['meta']['dataGranularity']==interval
    t=a['timestamp']
    print(code,interval,len(t),dt.datetime.fromtimestamp(t[0],KST),dt.datetime.fromtimestamp(t[-1],KST))

if __name__=='__main__':
    check()
    owned(DATA).mkdir(exist_ok=True)
    if (DATA/'manifest.json').exists():raise FileExistsError('sealed')
    for c in ('069500','229200'):
        for v in ('5m','15m'):get(c,v)
    seal(DATA)
