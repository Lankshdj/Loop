"""Materialize independent physical decoder layers from a loaded shared model."""
from copy import deepcopy

from torch import nn


def grow_core(model, *, loopres):
    """Expand in place before creating the optimizer. Keep global gates/readout on the parent."""
    cfg = model.config
    if getattr(cfg, "independent_core", False):
        raise ValueError("Checkpoint already has independent core layers")
    if loopres:
        first, end = cfg.loop_layers
        passes = cfg.steps
    else:
        first, end = cfg.loop_start, cfg.loop_end
        passes = 2

    layers = model.model.layers
    if len(layers) != cfg.num_hidden_layers or not 0 <= first < end <= len(layers):
        raise ValueError("Inconsistent source depth or loop boundaries")
    if getattr(cfg, "mlp_only_layers", []) or getattr(cfg, "decoder_sparse_step", 1) != 1:
        raise ValueError("Irregular MoE layer placement requires an explicit physical expert layout")

    physical = list(layers[:first])
    for step in range(passes):
        for original in layers[first:end]:
            # Keep the original module for the last copy so all earlier copies can read
            # their own trained per-pass keys before the unused keys are discarded.
            layer = original if step == passes - 1 else deepcopy(original)
            if loopres:
                for name in ("attn_loop_key", "mlp_loop_key", "attn_content_key", "mlp_content_key"):
                    keys = getattr(layer, name)
                    setattr(layer, name, nn.ParameterList([keys[step]]))
            physical.append(layer)
    physical.extend(layers[end:])
    model.model.layers = nn.ModuleList(physical)
    if getattr(cfg, "layer_types", None) is not None:
        types = cfg.layer_types
        cfg.layer_types = types[:first] + types[first:end] * passes + types[end:]
    cfg.num_hidden_layers = len(physical)
    cfg.independent_core = True
    for i, layer in enumerate(physical):
        mixer = layer.linear_attn if getattr(layer, "layer_type", None) == "linear_attention" else layer.self_attn
        mixer.layer_idx = i
    return model
