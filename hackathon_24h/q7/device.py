from .guard import *
import contextlib,msvcrt,subprocess,ctypes,time
from pathlib import Path
SMI=Path(r'C:\Windows\System32\nvidia-smi.exe')
LOCK=WORK/'gpu.lock'
@contextlib.contextmanager
def exclusive(smi=SMI,lock=LOCK,probe=None):
    verify()
    if smi!=SMI or smi.resolve()!=SMI or owned(lock)!=LOCK:raise ValueError('refuse runtime path')
    with lock.open('a+b') as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if probe is None:
                def probe():
                    out=subprocess.check_output([str(smi),'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,creationflags=subprocess.CREATE_NO_WINDOW)
                    return out.strip().split(', ')
            name,free,busy=probe()
            if name!='NVIDIA TITAN RTX' or int(free)<15500 or int(busy)>70:raise RuntimeError('GPU occupied')
            if probe.__module__!=__name__:raise ValueError('test only')
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def network():
    use()
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,AutoConfig
    if not torch.cuda.is_available():raise RuntimeError('no cuda')
    torch.set_num_threads(3)
    torch.manual_seed(1915)
    cfg=AutoConfig.from_pretrained(BASE,local_files_only=True)
    cfg.quantization_config['bnb_4bit_compute_dtype']='float16'
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,padding_side='left')
    net=AutoModelForCausalLM.from_pretrained(BASE,config=cfg,local_files_only=True,trust_remote_code=False,
                dtype=torch.float16,device_map={'':0},use_safetensors=True,attn_implementation='sdpa')
    assert net.is_loaded_in_4bit
    net.config.use_cache=False
    for p in net.parameters():p.requires_grad_(False)
    return torch,tok,net
if __name__=='__main__':
    with exclusive():
        torch,tok,net=network()
        print(torch.__version__,torch.cuda.get_device_name(),net.model.layers[0].self_attn.q_proj.compute_dtype)
        with torch.no_grad():print(net(**tok('x',return_tensors='pt').to('cuda')).logits.shape)
