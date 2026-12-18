import os,sys,hashlib
from ownership import check,owned,ROOT
BASE=ROOT/'artifacts/models/D03_base'
LORA=ROOT/'artifacts/models/D03_adapter'
DATA=ROOT/'data/D03'
OUT=ROOT/'artifacts/experiments/D03'
WORK=ROOT/'local/D03'
LIB=WORK/'packages'
def verify(base=BASE,adapter=LORA,lib=LIB):
    check()
    for p,ref in [(base,BASE),(adapter,LORA),(lib,LIB)]:
        if owned(p)!=ref:raise ValueError('wrong asset')
    for p in (base,adapter):check(model=p)
    for p in [ROOT/'q7',DATA,OUT,WORK,BASE,LORA,LIB,WORK/'tmp',WORK/'hf']:
        owned(p)
        if p!=LIB:p.mkdir(exist_ok=True)
    for key in ['TEMP','TMP','TMPDIR','TORCH_HOME','HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR','CUDA_CACHE_PATH']:
        os.environ[key]=str(WORK/('hf' if key=='HF_HOME' else 'tmp'))
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',PYTHONNOUSERSITE='1')
def sha(p):
    with owned(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def use():
    verify()
    for p in [*BASE.glob('*'),*LORA.glob('*'),*LIB.glob('*')]:owned(p)
    if sha(BASE/'model.safetensors')!='99b85155b7bb40344d8c3938c8ec1147b27028804bca5d2e5559cb8e6533747d':raise ValueError('model')
    sys.path.insert(0,str(LIB))
