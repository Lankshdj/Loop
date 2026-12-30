"""vLLM 0.26.0 FULL CUDA Graph + torch.compile compatible LoopRes plugin for Qwen3-4B and Qwen3.5-2B trained checkpoints."""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
from typing import Sequence
import torch
import triton
import triton.language as tl
from safetensors.torch import load_file
from vllm.compilation.decorators import support_torch_compile
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM, Qwen3Model
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForConditionalGeneration, Qwen3_5Model

SIDE_SUBSTRS = (
    "_loop_key",
    "_content_key",
    "_content_norm",
    "prelude_key",
    "block_keys",
    "update_keys",
    "output_loop_key",
    "output_content_key",
    "output_content_norm",
)


@triton.jit
def _weighted_read_stacked(out, stacked, bias, key, EPS: tl.constexpr, H: tl.constexpr, B: tl.constexpr, N: tl.constexpr, stride_n):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    mask = col < H
    k = tl.load(key + col, mask, 0).to(tl.float32)
    accum = tl.full((B,), 0, tl.float32)
    total = 0.0
    peak = -float("inf")
    base = row * H + col
    for j in tl.static_range(N):
        x = tl.load(stacked + j * stride_n + base, mask, 0).to(tl.float32)
        score = tl.sum(x * k, 0) * tl.rsqrt(tl.sum(x * x, 0) / H + EPS) + tl.load(bias + j)
        new = tl.maximum(peak, score)
        p = tl.exp(score - new)
        old = tl.exp(peak - new)
        accum = old * accum + p * x
        total = old * total + p
        peak = new
    tl.store(out + base, accum / total, mask)


@torch.library.custom_op("loop_eval_v2::weighted_read", mutates_args=())
def weighted_read_op(stacked: torch.Tensor, key: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    # stacked: [N, T, H] contiguous
    n, t, h = stacked.shape
    out = torch.empty((t, h), device=stacked.device, dtype=stacked.dtype)
    _weighted_read_stacked[(t,)](out, stacked, bias, key, eps, h, triton.next_power_of_2(h), n, stacked.stride(0))
    return out


@weighted_read_op.register_fake
def _weighted_read_fake(stacked: torch.Tensor, key: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    return torch.empty((stacked.shape[1], stacked.shape[2]), device=stacked.device, dtype=stacked.dtype)


def _mix(sources: list[torch.Tensor], key: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
    x0 = sources[0]
    stacked = torch.stack([x.to(x0.dtype) for x in sources], dim=0).contiguous()
    return weighted_read_op(stacked, key, bias, eps)


def _build_reads(spec: dict, side: dict[str, torch.Tensor]):
    a, b, steps, nblocks = spec["a"], spec["b"], spec["steps"], spec["blocks"]
    keys = ["model.prelude_key"]
    params = []
    device = torch.cuda.current_device()

    def prepare(src_keys, loop_name, content_name, norm_name):
        bias = torch.stack([side[k].float() for k in src_keys]) @ side[loop_name].float()
        return ((side[norm_name + ".weight"].float() * side[content_name].float()).to(device).contiguous(),
                bias.to(device).contiguous())

    group = (b - a) // nblocks
    for t in range(steps):
        blocks = []
        for i in range(a, b):
            physical = i + t * (b - a) if spec["grown"] else i
            slot = 0 if spec["grown"] else t
            update = f"model.update_keys.{t}.{len(blocks)}"
            for name in ("attn", "mlp"):
                has_sum = name == "mlp" or (i - a) % group != 0
                p = f"model.layers.{physical}.{name}_"
                params.append(
                    prepare(
                        keys + blocks + ([update] if has_sum else []),
                        p + f"loop_key.{slot}",
                        p + f"content_key.{slot}",
                        p + "content_norm",
                    )
                )
            if (i - a + 1) % group == 0:
                blocks.append(f"model.block_keys.{t}.{len(blocks)}")
        if t + 1 < steps:
            keys += blocks
            if t >= spec["prev"]:
                del keys[1 : 1 + nblocks]
    params.append(prepare(keys + blocks, "model.output_loop_key", "model.output_content_key", "model.output_content_norm"))
    return params


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class PerfLoopV2DenseModel(Qwen3Model):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        root = Path(os.environ["LOOP_EVAL_ARTIFACT"])
        self.loop_layout = json.loads((root / "layout.json").read_text())
        self.loop_reads = _build_reads(self.loop_layout, load_file(str(root / "reads.safetensors")))

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        assert intermediate_tensors is None
        cfg = self.loop_layout
        h = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        first, last = cfg["a"], cfg["b"]
        width = last - first
        group = width // cfg["blocks"]
        eps = float(cfg["eps"])

        def ordinary(layer, x):
            x = x + layer.self_attn(positions=positions, hidden_states=layer.input_layernorm(x))
            return x + layer.mlp(layer.post_attention_layernorm(x))

        for i in range(first):
            h = ordinary(self.layers[i], h)
        window = [h]
        j = 0
        for t in range(cfg["steps"]):
            blocks = []
            for i in range(width):
                layer = self.layers[first + t * width + i]
                if i % group == 0:
                    h = None
                sources = window + blocks
                k, b = self.loop_reads[j]
                read = _mix(sources if h is None else sources + [h], k, b, eps)
                j += 1
                update = layer.self_attn(positions=positions, hidden_states=layer.input_layernorm(read))
                h = update if h is None else h + update
                k, b = self.loop_reads[j]
                read = _mix(sources + [h], k, b, eps)
                j += 1
                h = h + layer.mlp(layer.post_attention_layernorm(read))
                if (i + 1) % group == 0:
                    blocks.append(h)
            if t + 1 < cfg["steps"]:
                window += blocks
                if t >= cfg["prev"]:
                    del window[1 : 1 + cfg["blocks"]]
        k, b = self.loop_reads[j]
        h = _mix(window + blocks, k, b, eps)
        for i in range(first + cfg["steps"] * width, len(self.layers)):
            h = ordinary(self.layers[i], h)
        return self.norm(h)


class PerfLoopV2Dense(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        torch.nn.Module.__init__(self)
        from vllm.distributed import get_pp_group
        from vllm.model_executor.layers.logits_processor import LogitsProcessor
        from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
        from vllm.model_executor.models.utils import PPMissingLayer, maybe_prefix

        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = PerfLoopV2DenseModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def load_weights(self, weights):
        slots = defaultdict(list)
        for logical, physical in enumerate(self.model.loop_layout["layout"]):
            slots[physical].append(logical)

        def mapped():
            for name, value in weights:
                if any(s in name for s in SIDE_SUBSTRS):
                    continue
                m = re.match(r"^(model\.layers\.)(\d+)(\..*)$", name)
                if not m:
                    yield name, value
                    continue
                for i in slots[int(m[2])]:
                    yield f"{m[1]}{i}{m[3]}", value

        return super().load_weights(mapped())


class PerfLoopV2Hybrid(Qwen3_5ForConditionalGeneration):
    """Hybrid LoopRes vLLM adapter for Qwen3.5-2B with mamba_ssm_cache_dtype=float32 support."""
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        root = Path(os.environ["LOOP_EVAL_ARTIFACT"])
        self.loop_layout = json.loads((root / "layout.json").read_text())
        self.loop_reads = _build_reads(self.loop_layout, load_file(str(root / "reads.safetensors")))

    def load_weights(self, weights):
        slots = defaultdict(list)
        for logical, physical in enumerate(self.loop_layout["layout"]):
            slots[physical].append(logical)

        def mapped():
            for name, value in weights:
                if any(s in name for s in SIDE_SUBSTRS):
                    continue
                # Trained HybridLM stores model.layers.* / model.embed_tokens / model.norm -> prefix with language_model.
                if name.startswith("model.") and not name.startswith(("model.language_model.", "model.visual.")):
                    name = "model.language_model." + name[len("model."):]
                m = re.match(r"^(model\.language_model\.layers\.)(\d+)(\..*)$", name)
                if not m:
                    yield name, value
                    continue
                for i in slots[int(m[2])]:
                    yield f"{m[1]}{i}{m[3]}", value

        return super().load_weights(mapped())

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        assert intermediate_tensors is None
        stack = self.language_model.model
        cfg = self.loop_layout
        h = inputs_embeds if inputs_embeds is not None else stack.embed_tokens(input_ids)
        first, last = cfg["a"], cfg["b"]
        width = last - first
        group = width // cfg["blocks"]
        eps = float(cfg["eps"])

        def attention(layer, x):
            if getattr(layer, "layer_type", None) == "linear_attention":
                return layer.linear_attn(hidden_states=x)
            return layer.self_attn(positions=positions, hidden_states=x)

        def ordinary(layer, x):
            x = x + attention(layer, layer.input_layernorm(x))
            return x + layer.mlp(layer.post_attention_layernorm(x))

        for i in range(first):
            h = ordinary(stack.layers[i], h)
        window = [h]
        j = 0
        for t in range(cfg["steps"]):
            blocks = []
            for i in range(width):
                layer = stack.layers[first + t * width + i]
                if i % group == 0:
                    h = None
                sources = window + blocks
                k, b = self.loop_reads[j]
                read = _mix(sources if h is None else sources + [h], k, b, eps)
                j += 1
                update = attention(layer, layer.input_layernorm(read))
                h = update if h is None else h + update
                k, b = self.loop_reads[j]
                read = _mix(sources + [h], k, b, eps)
                j += 1
                h = h + layer.mlp(layer.post_attention_layernorm(read))
                if (i + 1) % group == 0:
                    blocks.append(h)
            if t + 1 < cfg["steps"]:
                window += blocks
                if t >= cfg["prev"]:
                    del window[1 : 1 + cfg["blocks"]]
        k, b = self.loop_reads[j]
        h = _mix(window + blocks, k, b, eps)
        for i in range(first + cfg["steps"] * width, len(stack.layers)):
            h = ordinary(stack.layers[i], h)
        return stack.norm(h)
