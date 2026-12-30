"""A two-pass, gated Qwen3 with shared sparse global KV and pass-local window KV."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import Qwen3Config, __version__ as transformers_version
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Model, Qwen3PreTrainedModel, Qwen3RMSNorm, apply_rotary_pos_emb,
)


class LoopSettings:

    def __init__(self, loop_start=None, loop_end=None, global_topk=64, local_window=128,
                 query_chunk=16, initial_gate=(0.5, 0.5), gate_norm_eps=1e-5,
                 independent_core=False, **kwargs):
        self.independent_core = independent_core
        super().__init__(**kwargs)
        if (loop_start is None) != (loop_end is None):
            raise ValueError("specify both boundaries, or neither for proportional placement")
        if loop_start is None:
            # GLM-5.4 has 26 prelude, 28 repeated, and 24 coda layers.
            depth = self.num_hidden_layers
            loop_start = min(depth - 1, (depth * 26 + 39) // 78)
            loop_end = max(loop_start + 1, (depth * 54 + 39) // 78)
        if not 0 <= loop_start < loop_end <= self.num_hidden_layers:
            raise ValueError("loop_start and loop_end must delimit a nonempty layer interval")
        if min(global_topk, local_window, query_chunk) < 1:
            raise ValueError("attention budgets must be positive")
        if len(initial_gate) != 2 or not all(0 < p < 1 for p in initial_gate):
            raise ValueError("provide two gate probabilities strictly between 0 and 1")
        if not math.isfinite(gate_norm_eps) or gate_norm_eps <= 0:
            raise ValueError("gate_norm_eps must be finite and positive")
        if any(t not in self.allowed_layers for t in getattr(self, "layer_types", ()) or ()) or self.attention_dropout != 0:
            raise ValueError("this implementation expects standard Qwen3 full attention and zero dropout")
        self.loop_start, self.loop_end = loop_start, loop_end
        self.global_topk, self.local_window, self.query_chunk = global_topk, local_window, query_chunk
        self.initial_gate = list(initial_gate)
        self.gate_norm_eps = gate_norm_eps


class LoopConfig(LoopSettings, Qwen3Config):
    model_type = "qwen3_glm54_loop"
    allowed_layers = ("full_attention",)


class LoopCache:
    """One full bank per physical layer and one rolling bank per repeated layer."""
    def __init__(self):
        self.length = 0
        self.full = {}
        self.local = {}


def append_kv(previous, key, value):
    if previous is None:
        return key, value
    return torch.cat((previous[0], key), dim=2), torch.cat((previous[1], value), dim=2)


def project(layer, hidden, rotary):
    attn = layer.self_attn
    x = layer.input_layernorm(hidden)
    shape = (*x.shape[:2], -1, attn.head_dim)
    q_raw = attn.q_proj(x)
    output_gate = None
    if q_raw.shape[-1] == 2 * attn.o_proj.in_features:
        q_raw, output_gate = q_raw.reshape(*x.shape[:2], -1, 2 * attn.head_dim).chunk(2, dim=-1)
        output_gate = output_gate.reshape(*x.shape[:2], -1)
    q = attn.q_norm(q_raw.reshape(shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
    v = attn.v_proj(x).view(shape).transpose(1, 2)
    if output_gate is None:
        q, k = apply_rotary_pos_emb(q, k, *rotary)
    else:
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb as partial_rope
        q, k = partial_rope(q, k, *rotary)
    return q, k, v, output_gate


def finish_layer(layer, hidden, context, output_gate):
    values = context.transpose(1, 2).reshape(*hidden.shape[:2], -1)
    if output_gate is not None:
        values = values * output_gate.sigmoid()
    hidden = hidden + layer.self_attn.o_proj(values)
    return hidden + layer.mlp(layer.post_attention_layernorm(hidden))


@torch.no_grad()
def select_keys(q, pooled_keys, visible, count):
    """One content-based position list per query, shared by all heads and both passes."""
    n = visible.shape[-1]
    if n <= count:
        return torch.arange(n, device=q.device).expand(q.shape[0], q.shape[2], -1)
    # Pool RoPE-rotated heads as a parameter-free indexer for a dense Qwen checkpoint.
    scores = q.mean(1, dtype=torch.float32) @ pooled_keys.transpose(1, 2)
    return scores.masked_fill(~visible, -torch.inf).topk(count, sorted=False).indices


def gather_bank(bank, indices):
    batch = torch.arange(indices.shape[0], device=indices.device)[:, None, None]
    return bank.transpose(1, 2)[batch, indices]  # [batch, query, positions, kv heads, dim]


def sparse_attention(q, global_kv, key_valid, query_pos, cfg, reused=None, local=None):
    global_k, global_v = global_kv
    pieces, selections = [], []
    gqa = q.shape[1] // global_k.shape[1]
    all_pos = torch.arange(global_k.shape[2], device=q.device)
    pooled_keys = None
    if reused is None and global_k.shape[2] > cfg.global_topk:
        pooled_keys = global_k.detach().mean(1, dtype=torch.float32)
    for start in range(0, q.shape[2], cfg.query_chunk):
        stop = start + cfg.query_chunk
        pos = query_pos[start:stop]
        queries = q[:, :, start:stop]
        visible = key_valid[:, None, :] & (all_pos <= pos[:, None])
        indices = (select_keys(queries, pooled_keys, visible, cfg.global_topk)
                   if reused is None else reused[:, start:stop])
        if reused is None:
            selections.append(indices)
        keys = gather_bank(global_k, indices)
        vals = gather_bank(global_v, indices)
        valid = visible.gather(-1, indices)
        if local is not None:
            lk, lv, origin = local
            width = min(cfg.local_window, lk.shape[2])
            locations = pos[:, None] - torch.arange(width, device=q.device)
            relative = (locations - origin).clamp(0, lk.shape[2] - 1)
            relative = relative.expand(q.shape[0], -1, -1)
            local_valid = (locations >= origin) & key_valid[:, locations.clamp_min(0)]
            keys = torch.cat((keys, gather_bank(lk, relative)), dim=2)
            vals = torch.cat((vals, gather_bank(lv, relative)), dim=2)
            valid = torch.cat((valid, local_valid), dim=-1)
        grouped_q = queries.transpose(1, 2).unflatten(2, (global_k.shape[1], gqa))
        scores = torch.einsum("bqhgd,bqshd->bqhgs", grouped_q, keys).float() / math.sqrt(q.shape[-1])
        mask = valid[:, :, None, None, :]
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        probs = scores.softmax(-1).masked_fill(~mask, 0).to(vals.dtype)
        context = torch.einsum("bqhgs,bqshd->bqhgd", probs, vals)
        pieces.append(context.flatten(2, 3).transpose(1, 2))
    return torch.cat(pieces, dim=2), (torch.cat(selections, dim=1) if selections else None)


class LoopForCausalLM(Qwen3PreTrainedModel):
    config_class = LoopConfig
    _tied_weights_keys = ({"lm_head.weight": "model.embed_tokens.weight"}
                          if int(transformers_version.split(".")[0]) >= 5 else ["lm_head.weight"])
    stack_type = Qwen3Model
    # HF Trainer should supply a token count for accumulation with variable lengths.
    accepts_loss_kwargs = True

    def __init__(self, config):
        super().__init__(config)
        self.model = self.stack_type(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # The GLM-5.3 and Qwen3 implementations both normalize in FP32 and
        # apply a learned per-channel scale. Each pass owns its own scale.
        self.gate_norms = nn.ModuleList(Qwen3RMSNorm(config.hidden_size, eps=config.gate_norm_eps)
                                        for _ in range(2))
        self.gates = nn.ModuleList(nn.Linear(config.hidden_size, 1) for _ in range(2))
        self.post_init()
        self.reset_gates()

    def reset_gates(self):
        for gate, p in zip(self.gates, self.config.initial_gate):
            nn.init.zeros_(gate.weight)
            nn.init.constant_(gate.bias, math.log(p / (1 - p)))

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids, attention_mask=None, labels=None, past_key_values=None,
                use_cache=False, logits_to_keep=0, num_items_in_batch=None, return_hidden=False):
        if self.training and (use_cache or past_key_values is not None):
            raise ValueError("KV cache is for inference")
        cache = past_key_values
        if cache is not None and not use_cache:
            raise ValueError("set use_cache=True when extending a cache")
        if use_cache and cache is None:
            cache = LoopCache()
        offset = cache.length if cache else 0
        batch, length = input_ids.shape
        total = offset + length
        if length == 0 or total > self.config.max_position_embeddings:
            raise ValueError("input exceeds the context limit or has no tokens")
        if attention_mask is None:
            attention_mask = torch.ones((batch, total), dtype=torch.bool, device=input_ids.device)
        if attention_mask.shape != (batch, total):
            raise ValueError("attention_mask must cover the complete prefix")
        valid = attention_mask.bool()
        pos = torch.arange(offset, total, device=input_ids.device)
        hidden = self.model.embed_tokens(input_ids)
        # Native DeltaNet's cached update consumes one new token at a time.
        if (offset and length > 1 and
                "linear_attention" in (getattr(self.config, "layer_types", None) or ())):
            if labels is not None or return_hidden:
                raise ValueError("A cached hybrid continuation expects inference logits")
            parts = [self(input_ids[:, j:j+1], attention_mask=valid[:, :offset+j+1],
                          past_key_values=cache, use_cache=True).logits for j in range(length)]
            return CausalLMOutputWithPast(logits=torch.cat(parts,1)[:, -logits_to_keep:, :],
                                          past_key_values=cache)
        positions = (valid.long().cumsum(1) - 1).clamp_min(0)[:, offset:]
        hybrid = "linear_attention" in (getattr(self.config, "layer_types", None) or ())
        if hybrid and cache is not None and not hasattr(cache, "recurrent"):
            from copy import copy
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
            recurrent_cfg = copy(self.config)
            types = self.config.layer_types
            a, b = self.config.loop_start, self.config.loop_end
            if not self.config.independent_core:
                recurrent_cfg.layer_types = types[:b] + types[a:b] + types[b:]
            recurrent_cfg.num_hidden_layers = len(recurrent_cfg.layer_types)
            cache.recurrent = Qwen3_5DynamicCache(recurrent_cfg)
        rotary = self.model.rotary_emb(hidden, positions[None].expand(3,-1,-1) if hybrid else positions)
        cfg = self.config
        global_banks, indices = {}, {}
        dense_mask = None
        dense_causal = offset == 0 and length > 1
        if not valid.all() or (offset and length > 1):
            dense_mask = valid[:, None, None, :] & (torch.arange(total, device=pos.device) <= pos[:, None])
            dense_causal = False

        def run_layer(hidden, i, phase, first_bank=None, first_indices=None):
            width = cfg.loop_end - cfg.loop_start
            # i is the physical layer for growth, and the original layer for sharing.
            layer = self.model.layers[i]
            if getattr(layer, "layer_type", None) == "linear_attention":
                mixer = layer.linear_attn
                if cache is not None:
                    mixer.layer_idx = i
                    if not cfg.independent_core and (phase == 2 or i >= cfg.loop_end):
                        mixer.layer_idx += width
                update = mixer(layer.input_layernorm(hidden), cache_params=cache.recurrent if cache else None,
                               cache_position=pos, attention_mask=valid[:, offset:] if not valid.all() else None)
                hidden = hidden + update
                hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
                return (hidden, None, None) if phase == 1 else hidden
            q, k, v, output_gate = project(layer, hidden, rotary)
            stores = (cache.local if phase == 2 else cache.full) if cache else None
            bank = append_kv(stores.get(i) if stores is not None else None, k, v)
            if phase == 0:
                # Native SDPA for the prelude and coda.
                context = F.scaled_dot_product_attention(q, *bank, attn_mask=dense_mask,
                                                        enable_gqa=True, is_causal=dense_causal)
            elif phase == 1:
                context, selected = sparse_attention(q, bank, valid, pos, cfg)
            else:
                local = (*bank, total - bank[0].shape[2])
                context, _ = sparse_attention(q, first_bank, valid, pos, cfg, first_indices, local)
            if stores is not None:
                stores[i] = (tuple(t[:, :, -cfg.local_window:].contiguous() for t in bank)
                             if phase == 2 else bank)
            result = finish_layer(layer, hidden, context, output_gate)
            return (result, bank, selected) if phase == 1 else result

        def run_local(*args):
            if self.training and getattr(self.model, "gradient_checkpointing", False):
                return checkpoint(run_layer, *args, use_reentrant=False)
            return run_layer(*args)

        def run(*args):
            layer = self.model.layers[args[1]]
            if hasattr(layer, "glm_step"):
                return layer.glm_step(run_local, *args)
            return run_local(*args)

        for i in range(cfg.loop_start):
            hidden = run(hidden, i, 0)
        for phase in (1, 2):
            before = hidden
            for i in range(cfg.loop_start, cfg.loop_end):
                if phase == 1:
                    hidden, global_banks[i], indices[i] = run(hidden, i, phase)
                else:
                    second = i + (cfg.loop_end - cfg.loop_start) if cfg.independent_core else i
                    hidden = run(hidden, second, phase, global_banks[i], indices[i])
            gate_input = self.gate_norms[phase - 1](before)
            gate = self.gates[phase - 1](gate_input.to(before.dtype)).float().sigmoid().to(hidden.dtype)
            hidden = before + gate * (hidden - before)
        coda = cfg.loop_end + (cfg.loop_end - cfg.loop_start) if cfg.independent_core else cfg.loop_end
        for i in range(coda, cfg.num_hidden_layers):
            hidden = run(hidden, i, 0)
        if cache is not None:
            cache.length = total
        hidden = self.model.norm(hidden)
        if return_hidden:
            return hidden
        if labels is None:
            logits = self.lm_head(hidden[:, -logits_to_keep:, :])
            return CausalLMOutputWithPast(logits=logits, past_key_values=cache)
        # Only supervised positions need vocabulary logits. Recompute chunks during backward.
        targets = labels[:, 1:]
        keep = targets != -100
        states, ids = hidden[:, :-1][keep], targets[keep]
        def token_loss(states_chunk, ids_chunk):
            return F.cross_entropy(self.lm_head(states_chunk).float(), ids_chunk, reduction="sum")
        loss = hidden.sum() * 0.
        for x, y in zip(states.split(128), ids.split(128)):
            loss = loss + (checkpoint(token_loss, x, y, use_reentrant=False)
                           if self.training else token_loss(x, y))
        denominator = num_items_in_batch if num_items_in_batch is not None else max(1, ids.numel())
        return CausalLMOutputWithPast(loss=loss / denominator)


LoopConfig.register_for_auto_class()
LoopForCausalLM.register_for_auto_class("AutoModelForCausalLM")
