"""Complete the truncated KOSCOM list for issuers exceeding the original 12-page collection.""" 
from collect_a08 import ROOT,check,owned,BASE,snapshot,seal
import json
DATA=ROOT/'data'/'tail_A08'
if __name__=='__main__':
    check()
    owned(DATA).mkdir(exist_ok=True)
    if (DATA/'manifest.json').exists():raise FileExistsError('sealed')
    for p in sorted((ROOT/'data/feeds_A08').glob('notice_*_12.json')):
        code=p.name.split('_')[1]
        a=json.loads(owned(p).read_bytes())['data']
        for page in range(13,81):
            if len(a)<99 or min(r['datetime'][:10] for r in a)<'2024-12-01':break
            url=BASE+'stock/'+code+'/disclosure?pageSize=99&page='+str(page)
            a=snapshot(DATA,f'notice_{code}_{page:02}',url,json.loads)
            assert all(r['itemCode']==code for r in a)
        else:raise RuntimeError('incomplete')
        print(code,page,min([r['datetime'] for r in a] or ['end']),flush=True)
    seal(DATA)
