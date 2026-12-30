"""Recompute groups of Ouro layers to bound long-context activation memory."""
from functools import partial
from types import MethodType

import torch
from torch.nn.functional import cross_entropy, linear
from torch.utils.checkpoint import checkpoint
from packed_layout import install_chunked_final_ce


def install_long_ce(network, group_size, loss_chunk_tokens=1024):
    """Reproduce Ouro's standard final-exit objective with grouped recomputation."""
    if not group_size:
        install_chunked_final_ce(network,chunk_size=loss_chunk_tokens)
        return
    plain_forward=network.forward
    decoder=network.model
    assert not decoder.has_sliding_layers and decoder.total_ut_steps==4

    def loss_sum(hidden,weight,target):
        return cross_entropy(linear(hidden,weight).float(),target,reduction='sum',ignore_index=-100)

    def forward(self,*args,packed_targets=None,**kwargs):
        if packed_targets is None:
            return plain_forward(*args,**kwargs)
        assert not args and kwargs.pop('exit_at_step')==3 and not kwargs.pop('use_weighted_exit')
        assert not kwargs.pop('use_cache') and kwargs.pop('attention_mask')=={'full_attention':None}
        tokens=kwargs.pop('input_ids')
        positions=kwargs.pop('logits_to_keep')
        explicit_pos=kwargs.pop('position_ids')
        cum_lengths=kwargs.pop('packed_cu_seqlens')
        lengths=kwargs.pop('packed_lengths')
        assert not kwargs,sorted(kwargs)
        hidden=decoder.embed_tokens(tokens)
        cache_pos=torch.arange(tokens.shape[1],device=tokens.device)
        rope=decoder.rotary_emb(hidden,explicit_pos)

        def run_block(h,*,layers,loop):
            for layer in layers:
                h=layer(h,attention_mask=None,position_ids=explicit_pos,use_cache=False,
                        cache_position=cache_pos,position_embeddings=rope,
                        past_key_value=None,current_ut=loop,
                        packed_cu_seqlens=cum_lengths,packed_lengths=lengths)
            return h

        layers=tuple(decoder.layers[:decoder.config.num_hidden_layers])
        for loop in range(4):
            for start in range(0,len(layers),group_size):
                block=partial(run_block,layers=layers[start:start+group_size],loop=loop)
                if self.training and torch.is_grad_enabled():
                    hidden=checkpoint(block,hidden,use_reentrant=False,preserve_rng_state=False)
                else:
                    hidden=block(hidden)
            hidden=decoder.norm(hidden)

        selected=hidden.index_select(1,positions).flatten(0,1)
        assert selected.shape[0]==packed_targets.numel()
        t=[]
        for h,ids in zip(selected.split(loss_chunk_tokens),packed_targets.split(loss_chunk_tokens)):
            if self.training and torch.is_grad_enabled():
                t.append(checkpoint(loss_sum,h,self.lm_head.weight,ids,use_reentrant=False,preserve_rng_state=False))
            else:
                t.append(loss_sum(h,self.lm_head.weight,ids))
        return {'loss':torch.stack(t).sum()}

    network.forward=MethodType(forward,network)
