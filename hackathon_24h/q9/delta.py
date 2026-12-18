"""Equivalent chunk recurrence for the PyTorch fallback. Compare outputs and gradients before use."""
def install(torch):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as model
    original=model.torch_chunk_gated_delta_rule
    def chunk(query,key,value,g,beta,chunk_size=64,initial_state=None,output_final_state=False,use_qk_l2norm_in_kernel=False):
        assert chunk_size==64
        dtype=query.dtype
        if use_qk_l2norm_in_kernel:
            query,key=[model.l2norm(x,dim=-1,eps=1e-6) for x in (query,key)]
        n=query.shape[1]
        pad=(-n)%64
        def blocks(x):
            x=x.transpose(1,2).float()
            return torch.nn.functional.pad(x,(0,0,0,pad)).unflatten(2,(-1,64))
        q=blocks(query)*(query.shape[-1]**-.5)
        k=blocks(key)
        v=blocks(value)
        b=blocks(beta[...,None])
        a=blocks(g[...,None]).cumsum(-2)
        decay=(a-a.transpose(-1,-2)).tril().exp().tril()
        t=(-(k*b)@k.transpose(-1,-2)*decay).tril(-1)
        eye=torch.eye(64,device=t.device,dtype=t.dtype)
        # Strict lower triangular T has T^64 = 0. Product of (I+T^(2^i)) equals (I-T)^-1.
        op=t+eye
        for _ in range(5):
            t=t@t
            op=op+op@t
        state=initial_state.float() if initial_state is not None else k.new_zeros((*k.shape[:2],k.shape[-1],v.shape[-1]))
        z=op@(v*b)
        key_update=op@(k*b*a.exp())
        out=[]
        for i in range(q.shape[2]):
            qi,ki,ai=q[:,:,i],k[:,:,i],a[:,:,i]
            delta=z[:,:,i]-key_update[:,:,i]@state
            out.append((qi*ai.exp())@state+((qi@ki.transpose(-1,-2))*decay[:,:,i])@delta)
            end=ai[:,:,-1:]
            state=state*end.exp()+(ki*(end-ai).exp()).transpose(-1,-2)@delta
        return torch.cat(out,dim=2)[:,:,:n].transpose(1,2).contiguous().to(dtype),state if output_final_state else None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1915)
        xs=[torch.randn(1,95,2,16,requires_grad=True) for _ in range(3)]+[-torch.rand(1,95,2,requires_grad=True),torch.rand(1,95,2,requires_grad=True)]
        def compare(fn):
            y,s=fn(*xs,use_qk_l2norm_in_kernel=True,output_final_state=True)
            return [y,s,*torch.autograd.grad(y.square().mean()+s.square().mean(),xs)]
        for a,b in zip(compare(original),compare(chunk)):
            torch.testing.assert_close(a,b,rtol=.0001,atol=1e-6)
    model.torch_chunk_gated_delta_rule=chunk
