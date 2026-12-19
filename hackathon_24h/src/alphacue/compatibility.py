"""Equivalent chunk recurrence for the PyTorch fallback. Compare outputs and gradients before use."""

from typing import Any

from .runtime import require


def install(torch: Any) -> None:
    from transformers.models.qwen3_5 import modeling_qwen3_5 as model

    original = model.torch_chunk_gated_delta_rule

    def chunk(
        query: Any,
        key: Any,
        value: Any,
        g: Any,
        beta: Any,
        chunk_size: int = 64,
        initial_state: Any = None,
        output_final_state: bool = False,
        use_qk_l2norm_in_kernel: bool = False,
    ) -> tuple[Any, Any]:
        require(chunk_size == 64, "Unsupported chunk size")
        dtype = query.dtype
        if use_qk_l2norm_in_kernel:
            query, key = [model.l2norm(x, dim=-1, eps=1e-6) for x in (query, key)]
        n = query.shape[1]
        pad = (-n) % 64

        def blocks(x: Any) -> Any:
            x = x.transpose(1, 2).float()
            return torch.nn.functional.pad(x, (0, 0, 0, pad)).unflatten(2, (-1, 64))

        q = blocks(query) * (query.shape[-1] ** -0.5)
        k = blocks(key)
        v = blocks(value)
        b = blocks(beta[..., None])
        a = blocks(g[..., None]).cumsum(-2)
        decay = (a - a.transpose(-1, -2)).tril().exp().tril()
        t = (-(k * b) @ k.transpose(-1, -2) * decay).tril(-1)
        eye = torch.eye(64, device=t.device, dtype=t.dtype)
        matrix = eye - t
        op = torch.linalg.solve_triangular(
            matrix, eye.expand_as(t), upper=False, unitriangular=True
        )
        state = (
            initial_state.float()
            if initial_state is not None
            else k.new_zeros((*k.shape[:2], k.shape[-1], v.shape[-1]))
        )
        z = op @ (v * b)
        key_update = op @ (k * b * a.exp())
        out = []
        for i in range(q.shape[2]):
            qi, ki, ai = q[:, :, i], k[:, :, i], a[:, :, i]
            delta = z[:, :, i] - key_update[:, :, i] @ state
            out.append(
                (qi * ai.exp()) @ state + ((qi @ ki.transpose(-1, -2)) * decay[:, :, i]) @ delta
            )
            end = ai[:, :, -1:]
            state = state * end.exp() + (ki * (end - ai).exp()).transpose(-1, -2) @ delta
        return torch.cat(out, dim=2)[:, :, :n].transpose(1, 2).contiguous().to(
            dtype
        ), state if output_final_state else None

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1915)
        xs = [torch.randn(1, 95, 2, 16, requires_grad=True) for _ in range(3)] + [
            -torch.rand(1, 95, 2, requires_grad=True),
            torch.rand(1, 95, 2, requires_grad=True),
        ]

        def compare(fn: Any) -> list[Any]:
            y, s = fn(*xs, use_qk_l2norm_in_kernel=True, output_final_state=True)
            return [y, s, *torch.autograd.grad(y.square().mean() + s.square().mean(), xs)]

        for a, b in zip(compare(original), compare(chunk), strict=True):
            torch.testing.assert_close(a, b, rtol=0.0001, atol=1e-6)
    model.torch_chunk_gated_delta_rule = chunk


def turing(net: Any, torch: Any) -> None:
    """Run unquantized residuals in FP32 and preserve the half-precision output head."""
    import bitsandbytes as bnb

    net.model.embed_tokens.register_forward_hook(lambda m, args, out: out.float())
    for name, p in net.named_parameters():
        if p.is_floating_point() and "embed_tokens" not in name and "lm_head" not in name:
            p.data = p.data.float()
        if "lm_head" in name:
            p.data = p.data.half()
    for mod in net.modules():
        if isinstance(mod, bnb.nn.Linear4bit):
            mod.compute_dtype = torch.float32
            mod.compute_type_is_set = True
    net.lm_head.register_forward_pre_hook(lambda m, args: (args[0].to(m.weight.dtype),))
