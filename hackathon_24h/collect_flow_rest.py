"""Complete the disjoint remainder of the A08 investor basket."""
import collect_a08 as feed
from collect import read,U,digest
from ownership import ROOT,check,owned
from concurrent.futures import ThreadPoolExecutor
DATA=ROOT/'data'/'flows_A08'
if __name__=='__main__':
    check()
    owned(DATA).mkdir(exist_ok=True)
    if (DATA/'manifest.json').exists():raise FileExistsError('sealed')
    feed.DATA=DATA
    codes=[r['code'] for r in read(U) if r['status']=='ok']
    basket=[c for c in codes if c not in set(codes[::4])]
    jobs=[]
    with ThreadPoolExecutor(3) as pool:
        for row in pool.map(feed.get,[(c,'flow') for c in basket]):
            jobs.append(row)
            if len(jobs)%20==0:print(len(jobs),row,flush=True)
    if feed.stop.is_set():raise RuntimeError('paused')
    errors=[r for r in jobs if r[-1]]
    print('errors',len(errors),errors[:4],flush=True)
    feed.seal(DATA,universe=digest(U),jobs=jobs,basket=basket)
