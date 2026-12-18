"""Turing: promote residuals and linear-attention state to FP32 to prevent overflow."""
from q7eval.launch9 import *
def stable():
    torch,tok,net=network()
    import bitsandbytes as bnb
    net.model.embed_tokens.register_forward_hook(lambda m,args,out:out.float())
    for name,p in net.named_parameters():
        if p.is_floating_point() and 'embed_tokens' not in name and 'lm_head' not in name:p.data=p.data.float()
        if 'lm_head' in name:p.data=p.data.half()
    for mod in net.modules():
        if isinstance(mod,bnb.nn.Linear4bit):
            mod.compute_dtype=torch.float32
            mod.compute_type_is_set=True
    net.lm_head.register_forward_pre_hook(lambda m,args:(args[0].to(m.weight.dtype),))
    return torch,tok,net
if __name__=='__main__':
    guard()
    stamp=sha(ROOT/'q7eval/fp32.py')
    p=owned(OUT/'fp32.sha256')
    if p.exists():assert p.read_text()==stamp
    else:p.write_text(stamp)
    train.network=stable
    train.launch()
