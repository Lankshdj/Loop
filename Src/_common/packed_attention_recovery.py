"""Padding-free, block-causal training layout for fixed-R Ouro."""
from itertools import accumulate

import torch
from torch.nn.functional import scaled_dot_product_attention
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def collate_packed(rows):
    """Keep source-row boundaries, independent positions, and response-only targets."""
    flat, pos, labels, lengths, targets = [], [], [], [], []
    for row in rows:
        tokens = row["input_ids"]
        length, response_start = len(tokens), row["prompt_tokens"]
        if not 1 <= response_start < length:
            raise ValueError(f"Invalid response boundary {response_start} of {length}")
        offset = len(flat)
        flat.extend(tokens)
        pos.extend(range(length))
        lengths.append(length)
        if row.get("dummy", False):
            labels.extend([-100] * length)
        else:
            labels.extend([-100] * response_start)
            labels.extend(tokens[response_start:])
            targets.extend(range(offset + response_start - 1, offset + length - 1))
    return {
        "input_ids": torch.tensor([flat], dtype=torch.long),
        "labels": torch.tensor([labels], dtype=torch.long),
        "position_ids": torch.tensor([pos], dtype=torch.long),
        "packed_cu_seqlens": torch.tensor([0, *accumulate(lengths)], dtype=torch.int32),
        "packed_lengths": tuple(lengths),
        "logit_positions": torch.tensor(targets or [0], dtype=torch.long),
    }


def install_packed_sdpa(backend):
    """Use native varlen attention, or a per-segment SDPA reference/fallback."""
    if backend not in ("native_varlen", "segmented_sdpa"):
        raise ValueError(backend)
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def attention(module, query, key, value, attention_mask, dropout=0.0,
                  scaling=None, sliding_window=None, packed_cu_seqlens=None,
                  packed_lengths=None, **kwargs):
        if packed_cu_seqlens is None:
            return original(module, query, key, value, attention_mask,
                            dropout=dropout, scaling=scaling, sliding_window=sliding_window, **kwargs)
        if attention_mask is not None or sliding_window is not None:
            raise ValueError("Packed Ouro requires full causal attention and an implicit block mask")
        if not (query.shape[0] == 1 and sum(packed_lengths) == query.shape[-2]):
            raise ValueError("Invalid packed stream length")
        if not packed_lengths or len(packed_lengths) == 1:
            return original(module, query, key, value, None, dropout=dropout, scaling=scaling, **kwargs)
        if backend == "native_varlen":
            if dropout:
                raise ValueError("The native packed path requires zero attention dropout")
            from torch.nn.attention.varlen import varlen_attn
            # Ouro's Q/K normalization and rotary path can produce fp32
            # despite training with mixed precision. Custom varlen is not
            # autocast-eligible like the stock SDPA operator is.
            dtype = torch.bfloat16
            q, k, v = [x.squeeze(0).transpose(0, 1).to(dtype).contiguous() for x in (query, key, value)]
            assert q.dtype == k.dtype == v.dtype == dtype
            max_length = max(packed_lengths)
            out = varlen_attn(q, k, v, packed_cu_seqlens, packed_cu_seqlens,
                              max_length, max_length, scale=scaling, window_size=(-1, 0),
                              enable_gqa=q.shape[-2] != k.shape[-2])
            return out.unsqueeze(0).contiguous(), None
        qs, ks, vs = (x.split(packed_lengths, dim=-2) for x in (query, key, value))
        segments = [
            scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout,
                                         scale=scaling, enable_gqa=q.shape[1] != k.shape[1])
            for q, k, v in zip(qs, ks, vs)
        ]
        return torch.cat(segments, dim=-2).transpose(1, 2).contiguous(), None

    ALL_ATTENTION_FUNCTIONS.register("sdpa", attention)


def install_chunked_final_ce(network,chunk_size=1024):
    """Compute exact final-exit CE without saving the full token×vocab matrix."""
    from types import MethodType

    from torch.nn.functional import cross_entropy, linear
    from torch.utils.checkpoint import checkpoint

    standard=network.forward

    def summed(h,w,targets):
        return cross_entropy(linear(h,w).float(),targets,ignore_index=-100,reduction="sum")

    def forward(self,*args,packed_targets=None,**kwargs):
        if packed_targets is None:
            return standard(*args,**kwargs)
        assert not args and kwargs.pop("exit_at_step")==3 and not kwargs.pop("use_weighted_exit")
        positions=kwargs.pop("logits_to_keep")
        _, states, _=self.model(**kwargs)
        hidden=states[3].index_select(1,positions).flatten(0,1)
        assert hidden.shape[0]==packed_targets.numel()
        totals=[]
        for h,t in zip(hidden.split(chunk_size),packed_targets.split(chunk_size)):
            if torch.is_grad_enabled():
                value=checkpoint(summed,h,self.lm_head.weight,t,use_reentrant=False,preserve_rng_state=False)
            else:
                value=summed(h,self.lm_head.weight,t)
            totals.append(value)
        return {"loss":torch.stack(totals).sum()}

    network.forward=MethodType(forward,network)
