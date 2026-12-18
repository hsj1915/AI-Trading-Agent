from .guard import *
import urllib.request as u,concurrent.futures as cf,time
PREFIX='https://huggingface.co/unsloth/Qwen2.5-7B-Instruct-bnb-4bit/resolve/bdd404162d94997f390efbfa660eb3f21cbbc81d/'
WHL='torch-2.8.0+cu126-cp313-cp313-win_amd64.whl'
def get(url,path,n,h):
    if path.exists() and sha(path)==h:return
    size=16*1024**2
    with owned(path).open('wb') as f:f.truncate(n)
    def part(i):
        lo=i*size
        hi=min(n,lo+size)-1
        for retry in range(6):
            try:
                req=u.Request(url,headers={'Range':f'bytes={lo}-{hi}'})
                with u.urlopen(req,timeout=75) as r:
                    if r.headers['Content-Range']!=f'bytes {lo}-{hi}/{n}':raise ValueError('range')
                    b=r.read()
                    if len(b)!=hi-lo+1:raise ValueError('length')
                with path.open('r+b') as f:f.seek(lo);f.write(b)
                return
            except Exception as ex:
                if retry==5:raise
                time.sleep(1+retry)
    with cf.ThreadPoolExecutor(8) as pool:
        for j,_ in enumerate(pool.map(part,range((n+size-1)//size))):
            if j%20==0:print(path.name,j,flush=True)
    if sha(path)!=h:raise ValueError('checksum')
    print('verified',path.name,flush=True)
if __name__=='__main__':
    verify()
    for name in ['config.json','generation_config.json','tokenizer_config.json','special_tokens_map.json','added_tokens.json','tokenizer.json','merges.txt','vocab.json']:
        p=owned(BASE/name)
        if not p.exists():p.write_bytes(u.urlopen(PREFIX+name,timeout=45).read())
    get('https://download-r2.pytorch.org/whl/cu126/'+WHL.replace('+','%2B'),WORK/WHL,2915433376,'3aa7da5cc6b7df0e8c0754dea339bd31cd21b5620e84f53b2ac4be47e8bb2179')
    get(PREFIX+'model.safetensors',BASE/'model.safetensors',5547254622,'99b85155b7bb40344d8c3938c8ec1147b27028804bca5d2e5559cb8e6533747d')
