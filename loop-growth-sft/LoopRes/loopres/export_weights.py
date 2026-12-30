"""Gather BF16 export tensors with bounded host memory while preserving sharded training weights."""
import torch
from torch.distributed.tensor import DTensor


EXPORT_RAM_LIMIT = 8 * 1024**3


def gather_export_weights(net, scratch, rank, ram_limit=EXPORT_RAM_LIMIT):
    # Preserve the native sharded state until a single tensor is needed. A
    # full FP32 CPU gather exceeds a 30B growth worker's entire RAM allocation.
    state = net.state_dict()
    total_bytes = sum(t.numel() * (2 if t.is_floating_point() else t.element_size())
                      for t in state.values())
    spill = total_bytes > ram_limit
    if spill and rank == 0:
        scratch.mkdir()
    weights = {}
    for index, (name, value) in enumerate(state.items()):
        tensor = value.detach()
        dtype = torch.bfloat16 if tensor.is_floating_point() else tensor.dtype
        if isinstance(tensor, DTensor):
            tensor = tensor.to(device=tensor.device_mesh.device_type, dtype=dtype).full_tensor()
        else:
            tensor = tensor.to(dtype=dtype)
        if rank == 0:
            cpu = tensor.cpu().contiguous()
            if spill and cpu.numel():
                path = scratch / f"{index}.pt"
                torch.save(cpu, path)
                cpu = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
            weights[name.removeprefix("model.")] = cpu
        del tensor
    return weights
