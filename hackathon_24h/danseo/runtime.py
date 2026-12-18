from pathlib import Path
"""Personal offline research only. CPU, pinned assets, private loopback."""
from .guard import *
import hashlib, json, shutil, zipfile, urllib.request as http, os
BIN=ROOT/'local/D01_cpu'
MODEL=ROOT/'artifacts/models/D01-Qwen3-0.6B-Q8_0.gguf'
EXE=BIN/'llama-server.exe'
ARCH=ROOT/'local/D01_bin.zip'
FILES={ARCH:('https://github.com/ggml-org/llama.cpp/releases/download/b13435/llama-b13435-bin-win-cpu-x64.zip','370cb8d2d0c1735a5fb83eec6d4a6916f39566b9fbb864baee9f0d409b47189c'),
       MODEL:('https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf','9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031')}

def digest(p):
    with owned(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def assets(exe=EXE,model=MODEL,verify=True):
    guard()
    if owned(exe)!=EXE or owned(model)!=MODEL:raise ValueError('runtime')
    check(model=model)
    owned(BIN)
    if verify:
        for p,(_,h) in FILES.items():
            if digest(p)!=h:raise ValueError('asset hash')
        with zipfile.ZipFile(ARCH) as z:
            names={Path(n).name:n for n in z.namelist() if n.endswith(('.exe','.dll'))}
            if set(p.name for p in BIN.iterdir())!=set(names):raise ValueError('unexpected file')
            for n in names:
                if digest(BIN/n)!=hashlib.sha256(z.read(names[n])).hexdigest():raise ValueError('binary')
    return exe,model

def download():
    assets(verify=False)
    for p,(uri,h) in FILES.items():
        if not owned(p).exists():
            with http.urlopen(http.Request(uri,headers={'User-Agent':'Mozilla/5.0'}),timeout=60) as r,p.open('xb') as f:
                shutil.copyfileobj(r,f)
        print(p,p.stat().st_size,digest(p),flush=True)
        if digest(p)!=h:raise ValueError('checksum')
    BIN.mkdir(exist_ok=True)
    with zipfile.ZipFile(ARCH) as z:
        for n in z.namelist():
            if n.endswith(('.exe','.dll')):
                with owned(BIN/Path(n).name,BIN).open('xb') as f:f.write(z.read(n))
    assets()

if __name__=='__main__':download()

