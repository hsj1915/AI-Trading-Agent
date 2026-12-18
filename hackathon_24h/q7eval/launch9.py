"""D04 runtime fix before first optimizer step. Align unquantized residual and head on Turing."""
import q9.train as train
from q9.device import network
from q9.guard import OUT,ROOT,sha,owned,guard
def turing():
    torch,tok,net=network()
    for p in net.parameters():
        if p.dtype==torch.bfloat16:p.data=p.data.half()
    net.lm_head.register_forward_pre_hook(lambda mod,args:(args[0].to(mod.weight.dtype),))
    print('types',net.model.embed_tokens.weight.dtype,net.lm_head.weight.dtype,flush=True)
    return torch,tok,net
if __name__=='__main__':
    guard()
    stamp=sha(ROOT/'q7eval/launch9.py')
    p=owned(OUT/'turing.sha256')
    if p.exists():assert p.read_text()==stamp
    else:p.write_text(stamp)
    train.network=turing
    train.launch()
