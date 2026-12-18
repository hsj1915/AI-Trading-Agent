from q7.guard import verify,WORK,LIB,sha,ROOT,check,owned,sys,os
BASE=ROOT/'artifacts/models/D04_base'
LORA=ROOT/'artifacts/models/D04_adapter'
OUT=ROOT/'artifacts/experiments/D04'
PKG=ROOT/'local/D04'
MODEL_HASH='bc488058e3c236a104f503d06ac7347741a3e94da6c176efd3e1b4a0324c96a3'
def guard(base=BASE,lora=LORA,pkg=PKG):
    verify()
    for p,ref in [(base,BASE),(lora,LORA),(pkg,PKG)]:
        if owned(p)!=ref:raise ValueError('configuration')
    for p in (base,lora):check(model=p)
    for p in [ROOT/'q9',base,lora,pkg,OUT]:
        owned(p).mkdir(exist_ok=True)
        for f in p.iterdir():owned(f)
    os.environ['HF_HOME']=str(owned(PKG/'hf'))
    os.environ['TOKENIZERS_PARALLELISM']='false'
def init():
    guard()
    if sha(BASE/'model.safetensors')!=MODEL_HASH:raise ValueError('checksum')
    sys.path[:0]=[str(PKG),str(LIB)]
