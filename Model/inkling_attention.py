"""Memory-bounded Inkling training attention using the release model's BF16 operations."""
import torch
from torch.utils.checkpoint import checkpoint


def training_attention(layer, query, key, value, hidden, positions, chunk=128):
    # The caller passes one unpadded, cache-free document. Every query sees its
    # full causal prefix (or its configured sliding window), regardless of chunk size.
    length = query.size(2)
    relative = layer.relative_position_bias
    groups = layer.num_key_value_groups

    def tile(q, k, v, h, p, kp):
        distance = p.unsqueeze(-1) - kp.unsqueeze(-2)
        allowed = distance >= 0
        if layer.sliding_window is not None:
            allowed = allowed & (distance < layer.sliding_window)
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        logits = (q @ k.transpose(-1, -2)) * layer.scaling
        # RelativePositionBias uses one shared positional layout per document.
        bias = relative(h, distance[0], p)
        logits = (logits + bias).masked_fill(~allowed[:, None], -torch.inf)
        sink = layer.sink_proj(h).transpose(1, 2).unsqueeze(-1)
        probs = torch.cat((logits, sink), dim=-1).float().softmax(dim=-1)[..., :-1].to(q.dtype)
        return (probs @ v).transpose(1, 2).contiguous()

    if hidden.size(0) != 1 or length != key.size(2):
        raise ValueError("Inkling 801 attention expects one complete document and no past cache")
    outputs = []
    for start in range(0, length, chunk):
        end = min(start + chunk, length)
        first = max(0, start - layer.sliding_window + 1) if layer.sliding_window else 0
        args = (query[:, :, start:end], key[:, :, first:end], value[:, :, first:end],
                hidden[:, start:end], positions[:, start:end], positions[:, first:end])
        if layer.training and torch.is_grad_enabled():
            outputs.append(checkpoint(tile, *args, use_reentrant=False, preserve_rng_state=False))
        else:
            outputs.append(tile(*args))
    return torch.cat(outputs, dim=1)
