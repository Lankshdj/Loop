"""GLM-style two-pass adapter for Qwen3.5-2B-Base text backbone."""
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

from .modeling_loop import LoopForCausalLM, LoopSettings


class HybridLoopConfig(LoopSettings, Qwen3_5TextConfig):
    model_type = "qwen35_text_glm54_loop"
    allowed_layers = ("full_attention", "linear_attention")


class HybridLoopLM(LoopForCausalLM):
    config_class = HybridLoopConfig
    stack_type = Qwen3_5TextModel


HybridLoopConfig.register_for_auto_class()
HybridLoopLM.register_for_auto_class("AutoModelForCausalLM")
