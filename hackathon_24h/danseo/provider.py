from .runtime import *
from contextlib import contextmanager
import sys, subprocess, secrets, time, socket

@contextmanager
def cpu():
    exe,model=assets()
    token=secrets.token_hex(24)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    env={k:os.environ[k] for k in ['SystemRoot','WINDIR'] if k in os.environ}
    env.update(PATH=str(BIN),TMP=str(ROOT/'local'),TEMP=str(ROOT/'local'),LLAMA_API_KEY=token)
    args=[str(exe),'-m',str(model),'--host','127.0.0.1','--port',str(port),'-ngl','0','-t','5','-c','2048','-np','1','--no-webui']
    opener=http.build_opener(http.ProxyHandler({}))
    def request(route,obj=None):
        req=http.Request(f'http://127.0.0.1:{port}/'+route,None if obj is None else json.dumps(obj).encode(),
                         headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
        with opener.open(req,timeout=25) as r:return json.load(r)
    def generate(prompt,grammar):
        t=time.monotonic()
        out=request('completion',dict(prompt=prompt,grammar=grammar,n_predict=40,temperature=0,seed=1915,cache_prompt=True))
        return out['content'],round(time.monotonic()-t,3),out.get('tokens_predicted')
    with owned(ROOT/'local/D01_cpu.log').open('ab') as log:
        proc=subprocess.Popen(args,cwd=BIN,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            for _ in range(50):
                if proc.poll() is not None:raise RuntimeError('server stopped')
                try:
                    if request('health')['status']=='ok':break
                except OSError:time.sleep(.25)
            else:raise TimeoutError
            yield generate
        finally:
            if proc.poll() is None:proc.terminate()
            proc.wait(timeout=15)
