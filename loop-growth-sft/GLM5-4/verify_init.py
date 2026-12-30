"""Check every GLM-style initialization tensor against the HF architecture using meta tensors."""
import argparse
import json
from pathlib import Path
import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM


def verify(path):
    config = AutoConfig.from_pretrained(path,trust_remote_code=True)
    if getattr(config, "gate_norm_eps", None) != 1e-5 or list(config.initial_gate) != [0.5, 0.5]:
        raise ValueError(f"{path}: expected the affine RMSNorm and 0.5/0.5 gate initialization")
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config,trust_remote_code=True)
    expected = {k:tuple(t.shape) for k,t in model.state_dict().items()}
    index=json.loads((path/"model.safetensors.index.json").read_text())["weight_map"]
    for i in range(2):
        if f"gate_norms.{i}.weight" not in index:
            raise ValueError(f"{path}: missing RMSNorm scale for pass {i + 1}")
    if config.tie_word_embeddings and "lm_head.weight" not in index:
        expected.pop("lm_head.weight")
    if expected.keys()!=index.keys():
        raise ValueError(f"Missing/extra tensors: {expected.keys()^index.keys()}")
    for name in set(index.values()):
        with safe_open(path/name,framework="pt") as f:
            if set(f.keys())!={k for k,v in index.items() if v==name}:
                raise ValueError(f"Bad index for {name}")
            for k in f.keys():
                if tuple(f.get_slice(k).get_shape())!=expected[k]:
                    raise ValueError(f"{k}: expected {expected[k]}")
                if k.startswith(("gates.", "gate_norms.")):
                    value = f.get_tensor(k)
                    target = 1.0 if k.startswith("gate_norms.") else 0.0
                    if not torch.all(value == target):
                        raise ValueError(f"{path}: invalid gate initialization for {k}")
    print(f"{path.name}: {len(index):,} tensors, [{config.loop_start},{config.loop_end}), OK")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",type=Path,nargs="+")
    for path in p.parse_args().paths:
        verify(path)
