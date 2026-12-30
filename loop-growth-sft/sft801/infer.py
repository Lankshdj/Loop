"""Sample from any 801 Qwen checkpoint with the same prompt and cached decoder."""
import argparse
from itertools import chain
from importlib import import_module
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "LoopRes"))
import loopres  # register the LoopRes architectures for AutoModel
generate = import_module("GLM5-4.infer").generate


def stop_ids(model, tok, path):
    config = getattr(model, "generation_config", None)
    if config is None and (Path(path) / "generation_config.json").is_file():
        config = GenerationConfig.from_pretrained(path)
    eos = (config or model.config).eos_token_id
    ids = set(eos if isinstance(eos, list) else [eos])
    ids.update([tok.eos_token_id, tok.get_vocab().get("<|im_end|>")])
    return ids - {None}


class HostMLP(torch.nn.Module):
    """Evaluate with temporary GPU weights. Keep the original expert storage on CPU."""
    def __init__(self, mlp, device):
        super().__init__()
        self.mlp = mlp.cpu()
        self.device = device

    def forward(self, *args, **kwargs):
        tensors = chain(self.mlp.named_parameters(), self.mlp.named_buffers())
        weights = {name: tensor.to(self.device) for name, tensor in tensors}
        return torch.func.functional_call(self.mlp, weights, args, kwargs, strict=True)


def offload_mlps(model, device):
    """Offload whole MLPs (including MoE experts); keep attention, gates and caches on device."""
    if torch.device(device).type != "cuda":
        raise ValueError("--cpu-offload requires a CUDA execution device")
    blocks = [(layer, layer.mlp) for layer in model.model.layers]
    for layer, mlp in blocks:
        layer.mlp = torch.nn.Identity()
    model.to(device)
    for layer, mlp in blocks:
        layer.mlp = HostMLP(mlp, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--template", type=Path, default=ROOT.parent / "Config/prompts/chatml_prompt.json")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=32768)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--cpu-offload", action="store_true", help="Stage decoder MLPs and experts on CPU for single-GPU inference")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, trust_remote_code=True, dtype="auto").eval()
    tok = AutoTokenizer.from_pretrained(args.checkpoint, config=model.config)
    template = json.loads(args.template.read_text())
    text = template["input_prefix"] + args.question.strip() + template["input_suffix"]
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(args.device)
    if args.cpu_offload:
        offload_mlps(model, args.device)
    else:
        model.to(args.device)
    budget = args.max_new_tokens
    if ids.size(1) + budget > int(model.config.max_position_embeddings):
        model.config.max_position_embeddings = int(ids.size(1) + budget)
    stops = stop_ids(model, tok, args.checkpoint)
    tokens = generate(model, ids, budget, args.temperature, args.top_p, stops)
    print(tok.decode(tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
