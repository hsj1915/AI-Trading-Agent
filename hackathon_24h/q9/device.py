from .guard import *
from q7.device import exclusive
from .delta import install
def network():
    init()
    import torch
    from transformers import AutoTokenizer,AutoConfig,Qwen3_5ForCausalLM
    torch.set_num_threads(3)
    torch.manual_seed(1915)
    install(torch)
    cfg=AutoConfig.from_pretrained(BASE,local_files_only=True)
    cfg.quantization_config['bnb_4bit_compute_dtype']='float16'
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,trust_remote_code=False)
    net=Qwen3_5ForCausalLM.from_pretrained(BASE,config=cfg,local_files_only=True,dtype=torch.float16,device_map={'':0},use_safetensors=True,attn_implementation='sdpa')
    assert net.is_loaded_in_4bit
    net.config.use_cache=False
    for p in net.parameters():p.requires_grad_(False)
    return torch,tok,net
