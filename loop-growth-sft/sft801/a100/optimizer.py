"""Move the two FP32 Adam moments to CPU between updates."""
from contextlib import contextmanager
from torch.distributed.tensor import DTensor


def offload_moments(opt):
    metadata={}
    def unpack(optimizer,args,kwargs):
        for (p,k),(dev,spec) in metadata.items():
            t=optimizer.state[p][k].to(dev)
            if spec:
                mesh,placements,shape,stride=spec
                t=DTensor.from_local(t,mesh,placements,run_check=False,shape=shape,stride=stride)
            optimizer.state[p][k]=t
        metadata.clear()
    def pack(optimizer,args,kwargs):
        for p,state in optimizer.state.items():
            for k in ('exp_avg','exp_avg_sq'):
                t=state[k]
                spec=(t.device_mesh,t.placements,t.shape,t.stride()) if isinstance(t,DTensor) else None
                local=t.to_local() if spec else t
                metadata[p,k]=(local.device,spec)
                state[k]=local.detach().to('cpu',copy=True)
    opt.register_step_pre_hook(unpack)
    opt.register_step_post_hook(pack)
    # A resumed optimizer already has moments. DCP needs their original
    # DTensor placements when serializing rather than local CPU shard shapes.
    pack(opt, (), {})
    @contextmanager
    def checkpoint_moments():
        unpack(opt, (), {})
        try:
            yield
        finally:
            pack(opt, (), {})
    return checkpoint_moments
