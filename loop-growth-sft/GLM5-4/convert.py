"""Create a loadable, two-pass text LM initialization from local Qwen Base weights."""
import argparse
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from modeling_loop import LoopConfig


def convert(source, dest, start=None, end=None, topk=64, window=128, link=False):
    source = source.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    raw = json.loads((source / "config.json").read_text())
    family = raw["model_type"]
    if raw.get("quantization_config"):
        raise ValueError("Expected unquantized weights")
    module, arch, cls = "modeling_loop", "LoopForCausalLM", LoopConfig
    if family == "qwen3_5":
        # Import as a package so the same relative imports work in HF exports.
        import importlib
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        variants = importlib.import_module("GLM5-4.modeling_variants")
        cls, arch = variants.HybridLoopConfig, "HybridLoopLM"
        module = "modeling_variants"
    elif family != "qwen3":
        raise ValueError(f"Unsupported backbone {family}")
    if family == "qwen3_5":
        raw = dict(raw["text_config"])
    raw.pop("model_type",None)
    raw.pop("architectures",None)
    cfg = cls(**raw,loop_start=start,loop_end=end,global_topk=topk,local_window=window)
    cfg.architectures = [arch]
    cfg.auto_map = {"AutoConfig":f"{module}.{cls.__name__}", "AutoModelForCausalLM":f"{module}.{arch}"}
    index_name = "model.safetensors.index.json"
    orig = json.loads((source/index_name).read_text())["weight_map"]
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"converted"
        stage.mkdir()
        weights = {}
        total = 0
        for name in sorted(set(orig.values())):
            src = source/name
            # HF gives the unsharded canonical name precedence over an index.
            # The output always has a second shard for gates.
            shard = "backbone-00001.safetensors" if name=="model.safetensors" else name
            with safe_open(src,framework="pt") as tensors:
                if set(tensors.keys()) != {key for key,shard in orig.items() if shard==name}:
                    raise ValueError(f"Invalid index in {src}")
                if family == "qwen3_5":
                    text = {}
                    for key in tensors.keys():
                        if key.startswith("model.language_model.") or key=="lm_head.weight":
                            text[key.replace("model.language_model.","model.",1)] = tensors.get_tensor(key)
                    if text:
                        save_file(text,stage/shard,metadata={"format":"pt"})
                        weights.update(dict.fromkeys(text,shard))
                        total += sum(t.nbytes for t in text.values())
                else:
                    if link:
                        (stage/shard).symlink_to(src)
                    else:
                        shutil.copyfile(src,stage/shard)
                    weights.update(dict.fromkeys(tensors.keys(),shard))
        if family!="qwen3_5":
            total = json.loads((source/index_name).read_text())["metadata"]["total_size"]
        for name in ("LICENSE","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt",
                     "special_tokens_map.json","added_tokens.json","chat_template.jinja","generation_config.json"):
            if (source/name).is_file():
                shutil.copy2(source/name,stage/name)
        dtype = getattr(torch,raw.get("torch_dtype",raw.get("dtype","bfloat16")))
        gates = {}
        for i,p in enumerate(cfg.initial_gate):
            gates[f"gate_norms.{i}.weight"] = torch.ones(cfg.hidden_size,dtype=dtype)
            gates[f"gates.{i}.weight"] = torch.zeros((1,cfg.hidden_size),dtype=dtype)
            gates[f"gates.{i}.bias"] = torch.tensor([math.log(p/(1-p))],dtype=dtype)
        save_file(gates,stage/"loop-gates.safetensors",metadata={"format":"pt"})
        weights.update(dict.fromkeys(gates,"loop-gates.safetensors"))
        (stage/index_name).write_text(json.dumps(dict(metadata=dict(total_size=total+sum(t.nbytes for t in gates.values())),weight_map=weights),indent=2)+"\n")
        cfg.save_pretrained(stage)
        for file in {"modeling_loop.py",module+".py"}:
            shutil.copyfile(Path(__file__).with_name(file),stage/file)
        stage.rename(dest)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=Path("checkpoints/Qwen3.5-2B-Base"))
    p.add_argument("--output",type=Path,default=Path("checkpoints/801-affine/Qwen3.5-2B-Base"))
    p.add_argument("--loop-start",type=int)
    p.add_argument("--loop-end",type=int)
    p.add_argument("--global-topk",type=int,default=64)
    p.add_argument("--local-window",type=int,default=128)
    p.add_argument("--link-shards",action="store_true",help="Reference immutable shared source shards in place")
    a=p.parse_args()
    convert(a.source,a.output,a.loop_start,a.loop_end,a.global_topk,a.local_window,a.link_shards)
