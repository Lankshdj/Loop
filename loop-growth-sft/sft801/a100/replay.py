import copy
from importlib import import_module

import torch

native = import_module("GLM5-4.modeling_loop").sparse_attention


class Replay(torch.autograd.Function):
    """Wide forward; replay original query tiles for the bank gradient."""
    @staticmethod
    def forward(ctx, q, k, v, valid, pos, cfg, ids, lk, lv, origin, width):
        local = None if lk is None else (lk, lv, origin)
        fast = copy.copy(cfg)
        fast.query_chunk = width
        y, generated = native(q, (k, v), valid, pos, fast, ids, local)
        idx = generated if ids is None else ids
        ctx.save_for_backward(q, k, v, valid, pos, idx, lk, lv)
        ctx.cfg, ctx.origin = cfg, origin
        ctx.mark_non_differentiable(idx)
        return y, idx

    @staticmethod
    def backward(ctx, dy, _):
        q, k, v, valid, pos, idx, lk, lv = ctx.saved_tensors
        ins = [x.detach().requires_grad_(True) for x in (q,k,v)]
        if lk is not None:
            ins.extend(x.detach().requires_grad_(True) for x in (lk, lv))
        cfg = copy.copy(ctx.cfg)
        cfg.query_chunk = 16
        with torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            y, _ = native(ins[0], tuple(ins[1:3]), valid, pos, cfg, idx,
                          (ins[3],ins[4],ctx.origin) if lk is not None else None)
            grads = torch.autograd.grad(y, ins, dy)
        return (*grads[:3], None, None, None, None,
                *(grads[3:] if lk is not None else (None,None)), None, None)
