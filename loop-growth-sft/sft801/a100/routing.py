"""Keep sparse routing's GEMM/top-k at the original query tile while batching attention."""
from importlib import import_module

module=import_module('GLM5-4.modeling_loop')
native=module.select_keys

def stable(q,pooled_keys,visible,count):
    if q.size(2)<=16:
        return native(q,pooled_keys,visible,count)
    import torch
    return torch.cat([native(q[:,:,k:k+16],pooled_keys,visible[:,k:k+16],count) for k in range(0,q.size(2),16)],dim=1)
