"""Additional Table 6 backbones, using the native expert router and Gated DeltaNet."""
from copy import copy

import torch
from transformers import AutoConfig, AutoModelForCausalLM
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeConfig, Qwen3MoeDecoderLayer, Qwen3MoeForCausalLM, Qwen3MoeModel,
)
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer, Qwen3_5DynamicCache, Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration, Qwen3_5TextConfig, Qwen3_5TextModel,
)

from loopres.model import LoopConfigMixin, LoopLayer, LoopStackMixin


class MoeConfig(LoopConfigMixin, Qwen3MoeConfig):
    model_type = "loopres_qwen3_moe"


class MoeLayer(Qwen3MoeDecoderLayer):
    forward = LoopLayer.forward
    attention_update = LoopLayer.attention_update


class MoeStack(LoopStackMixin, Qwen3MoeModel):
    loop_layer_class = MoeLayer
    config_class = MoeConfig

    def forward(self, *args, **kwargs):
        result = super().forward(*args, **kwargs)
        return MoeModelOutputWithPast(**result)


class HybridConfig(LoopConfigMixin, Qwen3_5TextConfig):
    model_type = "loopres_qwen3_5_text"


class HybridLayer(Qwen3_5DecoderLayer):
    forward = LoopLayer.forward

    def attention_update(self, hidden, position_ids, position_embeddings, attention_mask,
                         past_key_values, cache_position, document_boundaries, linear_mask):
        if self.layer_type == "full_attention":
            return self.self_attn(hidden, position_ids=position_ids, position_embeddings=position_embeddings,
                                  attention_mask=attention_mask, past_key_values=past_key_values,
                                  cache_position=cache_position)[0]
        if document_boundaries is None:
            return self.linear_attn(hidden, cache_params=past_key_values,
                                    attention_mask=linear_mask, cache_position=cache_position)
        # The convolution and recurrent state must both restart at each packed document.
        return torch.cat([self.linear_attn(hidden[:, a:b].contiguous())
                          for a, b in zip(document_boundaries, document_boundaries[1:])], dim=1)


class HybridStack(LoopStackMixin, Qwen3_5TextModel):
    loop_layer_class = HybridLayer
    config_class = HybridConfig

    @staticmethod
    def set_cache_index(layer, index):
        mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
        mixer.layer_idx = index

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, past_key_values=None,
                use_cache=None, cache_position=None, inputs_embeds=None, **kwargs):
        h = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if (self.config.use_cache if use_cache is None else use_cache) and past_key_values is None:
            cache_config = copy(self.config)
            a, b = self.config.loop_layers
            types = self.config.layer_types
            if not self.config.independent_core:
                cache_config.layer_types = types[:a] + types[a:b] * self.config.steps + types[b:]
            cache_config.num_hidden_layers = len(cache_config.layer_types)
            past_key_values = Qwen3_5DynamicCache(cache_config)
        if cache_position is None:
            past = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(past, past + h.shape[1], device=h.device)
        if position_ids is None:
            position_ids = cache_position[None].expand(h.shape[0], -1)
        if position_ids.ndim == 3:
            position_ids = position_ids[0]
        boundaries = None
        if past_key_values is None and h.shape[0] == 1 and h.shape[1] > 1:
            starts = (position_ids[0, 1:] == 0).nonzero().flatten().tolist()
            if starts:
                boundaries = [0, *(i + 1 for i in starts), h.shape[1]]
        mask = create_causal_mask(self.config, h, attention_mask, cache_position, past_key_values,
                                  position_ids=position_ids)
        attention = dict(position_embeddings=self.rotary_emb(h, position_ids[None].expand(3, -1, -1)),
                         position_ids=position_ids, attention_mask=mask, past_key_values=past_key_values,
                         cache_position=cache_position, document_boundaries=boundaries,
                         linear_mask=self._update_linear_attn_mask(attention_mask, cache_position))
        return self.run_stack(h, attention, past_key_values)


class AdaptedLM:
    def __init__(self, config):
        # Native __init__ installs ties, generation defaults and the native LM head.
        super().__init__(config)
        self.model.__class__ = self.stack_class
        self.model.install_loop(config)


class MoeLM(AdaptedLM, Qwen3MoeForCausalLM):
    config_class = MoeConfig
    stack_class = MoeStack

    def _prepare_cache_for_generation(self, generation_config, *args, **kwargs):
        if generation_config.cache_implementation is None:
            generation_config.cache_implementation = "dynamic_full"
        return super()._prepare_cache_for_generation(generation_config, *args, **kwargs)


class HybridLM(AdaptedLM, Qwen3_5ForCausalLM):
    config_class = HybridConfig
    stack_class = HybridStack


def load_backbone(name, family, options, dtype, attention):
    native_config = AutoConfig.from_pretrained(name)
    if native_config.model_type != family:
        raise ValueError(f"Expected {family}, found {native_config.model_type} at {name}")
    kwargs = dict(dtype=dtype, attn_implementation=attention, output_loading_info=True)
    if family == "qwen3_moe":
        native, info = Qwen3MoeForCausalLM.from_pretrained(name, **kwargs)
        cls = MoeLM
    elif family == "qwen3_5":
        full, info = Qwen3_5ForConditionalGeneration.from_pretrained(name, **kwargs)
        # Transfer the text stack and LM head directly. No vision inputs in these experiments.
        native_config = full.config.text_config
        with torch.device("meta"):
            native = Qwen3_5ForCausalLM(native_config)
        native.model, native.lm_head = full.model.language_model, full.lm_head
        cls = HybridLM
    else:
        raise ValueError(f"Unknown backbone: {family}")
    if info["missing_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"Incomplete base checkpoint: {info['missing_keys']}, {info['mismatched_keys']}")
    if not options:
        return native
    values = native_config.to_dict()
    values.pop("model_type", None)
    config = cls.config_class(**values, **options)
    config._attn_implementation = attention
    native.__class__ = cls
    native.config = native.model.config = config
    native.model.__class__ = cls.stack_class
    native.model.install_loop(config)
    return native


for config, model in [(MoeConfig, MoeLM), (HybridConfig, HybridLM)]:
    AutoConfig.register(config.model_type, config)
    AutoModelForCausalLM.register(config, model)
