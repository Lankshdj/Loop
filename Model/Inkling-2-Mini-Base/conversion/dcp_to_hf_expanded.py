#!/usr/bin/env python3
"""Bit-exact, low-RAM Expanded (48-layer) Automodel DCP -> HF Inkling2LoopForCausalLM loader."""
import copy
import gc
import re
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn

_RENAMES_BEFORE_COMMON = [
    (re.compile(r"controllers\.attn\."), "q_message_gate."),
    (re.compile(r"controllers\.k\."), "k_message_gate."),
    (re.compile(r"controllers\.v\."), "v_message_gate."),
    (re.compile(r"controllers\.mlp\."), "mlp_message_gate."),
    (re.compile(r"_message_gate\.down_weight"), "_message_gate.down_proj.weight"),
    (re.compile(r"_message_gate\.gain_weight"), "_message_gate.message_gate_proj.weight"),
    (re.compile(r"_message_gate\.forget_weight"), "_message_gate.forget_gate_proj.weight"),
]

_RENAMES_COMMON = [
    (re.compile(r"model\.llm\.unembed\."), "lm_head."),
    (re.compile(r"model\.llm\."), "model."),
    (re.compile(r"embed\.weight"), "embed_tokens.weight"),
    (re.compile(r"embed_norm\."), "embed_tokens.embed_norm."),
    (re.compile(r"mlp\.experts\.w2_weight"), "mlp.experts.down_proj"),
    (re.compile(r"mlp\.gate\.bias"), "mlp.gate.e_score_correction_bias"),
    (re.compile(r"\.attn\."), ".self_attn."),
    (re.compile(r"self_attn\.wq_du"), "self_attn.q_proj.linear"),
    (re.compile(r"self_attn\.wk_dv"), "self_attn.k_proj.linear"),
    (re.compile(r"self_attn\.wv_dv"), "self_attn.v_proj.linear"),
    (re.compile(r"self_attn\.k_sconv\."), "self_attn.k_proj.sconv."),
    (re.compile(r"self_attn\.v_sconv\."), "self_attn.v_proj.sconv."),
    (re.compile(r"self_attn\.rel_logits_proj\."), "self_attn.relative_position_bias."),
    (re.compile(r"self_attn\.wr_du"), "self_attn.relative_position_bias.linear"),
    (re.compile(r"self_attn\.q_l2_clip\."), "self_attn.q_proj.norm."),
    (re.compile(r"self_attn\.rel_l2_clip\."), "self_attn.relative_position_bias.norm."),
    (re.compile(r"self_attn\.wo_ud"), "self_attn.o_proj.linear"),
    (re.compile(r"self_attn\.gate_attn"), "self_attn.o_proj.gate_proj"),
    (re.compile(r"self_attn\.attn_sink_proj"), "self_attn.sink_proj"),
    (re.compile(r"attn_sconv\."), "post_attention_convolution."),
    (re.compile(r"mlp_sconv\."), "post_mlp_convolution."),
    (re.compile(r"(convolution|sconv)\.weight(?!_)"), r"\1.conv1d.weight"),
    (re.compile(r"(convolution|sconv)\.static_w"), r"\1.static_weight"),
    (re.compile(r"(convolution|sconv)\.weight_proj"), r"\1.weight_proj.weight"),
    (re.compile(r"mlp_norm"), "post_attention_layernorm"),
    (re.compile(r"attn_norm"), "input_layernorm"),
    (re.compile(r"(q|k|v)_input_norm"), r"\1_input_layernorm"),
    (re.compile(r"attn_res\.mlp_queries\.(\d+)"), r"layers.\1.mlp_input.query"),
    (re.compile(r"attn_res\.output_query"), "final_input.query"),
]
_ATTN_QUERY_RE = re.compile(r"attn_res\.attn_queries\.(\d+)")


def _deinterleave_dim1(t: torch.Tensor) -> torch.Tensor:
    shape = list(t.shape)
    shape[1:2] = [shape[1] // 2, 2]
    return t.reshape(shape).transpose(1, 2).reshape(t.shape).contiguous()


def convert_released_dict_to_hf(
    rel_sd: dict[str, torch.Tensor],
    *,
    unpadded_vocab_size: int = 200058,
    dtype: torch.dtype | None = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Convert released `model.llm.*` state dict (from `adapter.to_hf`) to HF `Inkling2LoopForCausalLM` dict."""
    out: dict[str, torch.Tensor] = {}

    q_key = "model.llm.middle_cycle_cross_pass_queries"
    kv_key = "model.llm.middle_cycle_cross_pass_kv_queries"
    if q_key in rel_sd and kv_key in rel_sd:
        q = rel_sd.pop(q_key)
        kv = rel_sd.pop(kv_key)
        if dtype is not None and q.is_floating_point():
            q = q.to(dtype)
        if dtype is not None and kv.is_floating_point():
            kv = kv.to(dtype)
        q_u = q.unflatten(0, (-1, 2))
        kv_u = kv.unflatten(0, (-1, 2))
        out["model.message_input.query"] = torch.cat([q_u[:, :1], kv_u, q_u[:, 1:]], dim=1).contiguous()

    for k in list(rel_sd.keys()):
        v = rel_sd.pop(k)
        if dtype is not None and v.is_floating_point():
            v = v.to(dtype)

        new_k = k
        for pat, rep in _RENAMES_BEFORE_COMMON:
            new_k = pat.sub(rep, new_k)

        if "mlp.experts.w13_weight" in new_k:
            new_k = new_k.replace("mlp.experts.w13_weight", "mlp.experts.gate_up_proj")
            v = _deinterleave_dim1(v)

        for pat, rep in _RENAMES_COMMON:
            new_k = pat.sub(rep, new_k)

        m = _ATTN_QUERY_RE.search(new_k)
        if m is not None:
            new_k = _ATTN_QUERY_RE.sub(lambda mm: f"layers.{int(mm.group(1)) + 1}.attention_input.query", new_k)

        if new_k == "lm_head.weight":
            v = v[:unpadded_vocab_size].contiguous()

        out[new_k] = v
    return out


def load_expanded_dcp_as_hf(
    ckpt_dir: Path,
    base_raw: Path,
    text_init: Path,
    *,
    meta_only: bool = False,
):
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from nemo_automodel.components.models.inkling2.config import Inkling2LoopConfiguration
    from nemo_automodel.components.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter

    reader = dcp.FileSystemReader(str(ckpt_dir))
    meta = reader.read_metadata().state_dict_metadata
    model_meta = {k: v for k, v in meta.items() if k.startswith("model.")}

    if meta_only:
        native_sd = {
            k.removeprefix("model.").replace("._checkpoint_wrapped_module", ""):
            torch.empty(tuple(v.size), dtype=v.properties.dtype, device="meta")
            for k, v in model_meta.items()
        }
    else:
        raw_state = {k: torch.empty(tuple(v.size), dtype=v.properties.dtype) for k, v in model_meta.items()}
        dcp.load(raw_state, checkpoint_id=str(ckpt_dir), no_dist=True)
        native_sd = {k.removeprefix("model.").replace("._checkpoint_wrapped_module", ""): v for k, v in raw_state.items()}
        del raw_state
        gc.collect()

    am_cfg = Inkling2LoopConfiguration.from_pretrained(str(base_raw))
    am_cfg.quantization_config = None
    if hasattr(am_cfg.text_config, "quantization_config"):
        am_cfg.text_config.quantization_config = None
    adapter = Inkling2StateDictAdapter(am_cfg.text_config)
    unpadded_vocab = int(getattr(am_cfg.text_config, "unpadded_vocab_size", 200058))

    # Split 48-layer expanded native_sd into base (0..23), exp1 (24..35 -> 6..17), exp2 (36..47 -> 6..17), extra_message
    base_native, exp1_native, exp2_native, extra_msg_native = {}, {}, {}, {}
    for k in list(native_sd.keys()):
        v = native_sd.pop(k)
        if k.startswith("extra_message."):
            extra_msg_native[k.removeprefix("extra_message.")] = v
        elif k.startswith("layers."):
            li = int(k.split(".")[1])
            if li < 24:
                base_native[k] = v
            elif li < 36:
                exp1_native[k.replace(f"layers.{li}.", f"layers.{6 + (li - 24)}.", 1)] = v
            else:
                exp2_native[k.replace(f"layers.{li}.", f"layers.{6 + (li - 36)}.", 1)] = v
        else:
            base_native[k] = v
    del native_sd

    # Note: convert with dtype=None to preserve exact BF16/FP32 mixed dtypes (norms/scales/biases stay FP32, weights BF16!)
    # Wait: let's match TEXT_INIT / HF model parameter dtypes cleanly (all converted to model target dtype BF16 except FP32 buffers/norms if needed,
    # or dtype=torch.bfloat16 matching Inkling2LoopForCausalLM(hf_cfg).to(dtype=torch.bfloat16)!)
    # Check: in dcp_to_hf_inkling2_loop.py we preserved exact dtypes or cast to bf16; here let's cast floating weights to bfloat16 except FP32 norms/scales -> wait:
    # bench_infer_exp_h200_r1 builds model with `dtype=torch.bfloat16` (and keeps FP32 where modeling expects it).
    # Let's check exact dtypes of `text-init` vs `best-400`: `best-400` already stores weights in BF16 and norms/scales/queries in FP32!
    # Preserving native dtypes (`dtype=None`) preserves 100% bit-exact precision!
    rel_base = adapter.to_hf(base_native)
    del base_native
    hf_sd = convert_released_dict_to_hf(rel_base, unpadded_vocab_size=unpadded_vocab, dtype=None)
    del rel_base

    for pass_idx, exp_nat in ((0, exp1_native), (1, exp2_native)):
        rel_exp = adapter.to_hf(exp_nat)
        exp_nat.clear()
        conv = convert_released_dict_to_hf(rel_exp, unpadded_vocab_size=unpadded_vocab, dtype=None)
        del rel_exp
        for ck, cv in conv.items():
            if ck.startswith("model.layers."):
                parts = ck.split(".")
                hf_sd[f"model.independent_layers.{pass_idx}.{int(parts[2]) - 6}.{'.'.join(parts[3:])}"] = cv
        del conv

    if extra_msg_native:
        rel_msg = adapter.to_hf(extra_msg_native)
        extra_msg_native.clear()
        conv_msg = convert_released_dict_to_hf(rel_msg, unpadded_vocab_size=unpadded_vocab, dtype=None)
        del rel_msg
        for ck, cv in conv_msg.items():
            if ck.startswith("model.message_input."):
                hf_sd[ck.replace("model.message_input.", "model.extra_message.", 1)] = cv
        del conv_msg

    hf_cfg = Inkling2LoopTextConfig.from_pretrained(str(text_init))
    hf_cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(hf_cfg)
        model.model.independent_layers = nn.ModuleList([copy.deepcopy(model.model.layers[6:18]) for _ in range(2)])
        model.model.extra_message = copy.deepcopy(model.model.message_input)

    # Check exact shapes BEFORE assign=True
    expected_params = {n: tuple(p.shape) for n, p in model.named_parameters()}
    expected_bufs = {n: tuple(b.shape) for n, b in model.named_buffers()}
    shape_bad = []
    for k, v in hf_sd.items():
        if k in expected_params and tuple(v.shape) != expected_params[k]:
            shape_bad.append((k, tuple(v.shape), expected_params[k]))
        elif k in expected_bufs and tuple(v.shape) != expected_bufs[k]:
            shape_bad.append((k, tuple(v.shape), expected_bufs[k]))
    assert not shape_bad, f"Shape mismatches: {shape_bad[:5]}"

    missing, unexpected = model.load_state_dict(hf_sd, strict=False, assign=True)
    del hf_sd
    gc.collect()
    assert len(missing) == 0, f"Missing keys ({len(missing)}): {missing[:10]}"
    assert len(unexpected) == 0, f"Unexpected keys ({len(unexpected)}): {unexpected[:10]}"

    if not meta_only:
        # Materialize any non-persistent meta buffers (e.g. inv_freq / masks if any)
        for n, b in list(model.named_buffers()):
            if b.device.type == "meta":
                parts = n.split(".")
                mod = model
                for part in parts[:-1]:
                    mod = getattr(mod, part)
                mod.register_buffer(parts[-1], torch.zeros(b.shape, dtype=b.dtype), persistent=False)
        model.eval()
        model.gradient_checkpointing_disable()
    return model
