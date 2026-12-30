from loopres.model import LoopResConfig, LoopResForCausalLM

__all__ = ["LoopResConfig", "LoopResForCausalLM"]

# Register the additional checkpoint types with the Transformers auto classes.
from loopres import qwen_backbones as _qwen_backbones
