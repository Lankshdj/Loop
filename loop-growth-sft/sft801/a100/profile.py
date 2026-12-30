"""Execution settings used for full-batch 801 updates on A100 80 GB GPUs."""
from copy import copy
from dataclasses import dataclass
from importlib import import_module

import torch


@dataclass(frozen=True)
class Profile:
    world_size: int = 16
    kernel: str = "native"
    layer_reshard: bool | int = True
    root_reshard: bool | int = True
    cpu_moments: bool = False
    sync_every_microbatch: bool = False


def for_model(model, variant):
    glm = variant.startswith("glm54")
    if model == "Qwen3.5-2B-Base":
        kernel = "fla16k" if variant == "original" else "fla"
        if glm:
            kernel = "fla8k_glm"
        return Profile(8, kernel, layer_reshard=variant == "glm54_growth")
    if model == "Qwen3-4B-Base":
        return Profile(16, "native")
    raise ValueError(f"Unsupported paper model/variant: {model} / {variant}")


def install_fla(model, threshold):
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    for layer in model.model.layers:
        mixer = getattr(layer, "linear_attn", None)
        if mixer is None:
            continue
        if threshold == 0:
            mixer.chunk_gated_delta_rule = chunk_gated_delta_rule
            continue
        def by_length(*args, native=mixer.chunk_gated_delta_rule, **kwargs):
            query = args[0] if args else kwargs["q"]
            kernel = chunk_gated_delta_rule if query.shape[1] >= threshold else native
            return kernel(*args, **kwargs)
        mixer.chunk_gated_delta_rule = by_length


def install(model, variant, profile):
    kernel = profile.kernel
    if kernel == "native":
        return
    if kernel.startswith("fla"):
        threshold = {"fla": 0, "fla8k_glm": 8192, "fla16k": 16384}[kernel]
        install_fla(model, threshold)
        if kernel != "fla8k_glm":
            return
    if kernel == "mlp1024":
        for block in model.modules():
            if all(hasattr(block, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn")):
                def tiled(x, original=block.forward):
                    if x.size(-2) <= 1024:
                        return original(x)
                    return torch.cat([original(chunk) for chunk in x.split(1024, dim=-2)], dim=-2)
                block.forward = tiled
        if not variant.startswith("glm54"):
            return
    if kernel == "seg32":
        from .sparse import install as segmented_attention
        segmented_attention(model, "seg32")
        return

    from .routing import stable
    glm = import_module("GLM5-4.modeling_loop")
    glm.select_keys = stable
    if kernel not in ("replay", "fla8k_glm"):
        raise ValueError(kernel)
    original_attention = glm.sparse_attention
    from .replay import Replay
    def by_length(q, kv, valid, pos, config, reused=None, local=None):
        runtime = copy(config)
        runtime.query_chunk = 256 if q.size(2) >= 8192 else 16
        if kernel == "replay" and runtime.query_chunk == 256:
            y, indices = Replay.apply(q, *kv, valid, pos, config, reused,
                                      *(local if local is not None else (None, None, 0)), 256)
            return y, indices if reused is None else None
        return original_attention(q, kv, valid, pos, runtime, reused, local)
    glm.sparse_attention = by_length
