"""Expand the released Ouro Base and verify every loop exit before SFT."""
import argparse
import os
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
ASSETS = Path(os.environ.get("LOOP_ROOT", ROOT)).resolve()
NAMES = {"o14": "Ouro-1.4B-Base", "o26": "Ouro-2.6B-Base"}


def expanded_key(key, loop, width, loops):
    if key.startswith("model.layers."):
        prefix, suffix = key[len("model.layers."):].split(".", 1)
        layer = int(prefix)
        if not 0 <= layer < width:
            raise ValueError(f"Unexpected base decoder layer: {key}")
        return f"model.layers.{loop * width + layer}.{suffix}"
    if key == "model.norm.weight":
        return key if loop == loops - 1 else f"model.loop_norms.{loop}.weight"
    return key if loop == 0 else None


def write_weights(base, out, width, loops):
    index = base / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    weights = {}
    total_bytes = 0
    for i, file in enumerate(files):
        with safe_open(base / file, framework="pt") as source:
            for loop in range(loops):
                shard = {}
                for key in source.keys():
                    dest = expanded_key(key, loop, width, loops)
                    if dest is not None:
                        if dest in weights:
                            raise ValueError(f"Duplicate expanded tensor: {dest}")
                        shard[dest] = source.get_tensor(key)
                if shard:
                    name = f"model-loop-{loop + 1}-part-{i + 1}.safetensors"
                    save_file(shard, out / name, metadata={"format": "pt"})
                    weights.update(dict.fromkeys(shard, name))
                    total_bytes += sum(t.numel() * t.element_size() for t in shard.values())
    expected_norms = {expanded_key("model.norm.weight", i, width, loops) for i in range(loops)}
    if not expected_norms.issubset(weights):
        raise ValueError("Missing exit norm in the released checkpoint")
    (out / index.name).write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": weights}))


def prepare(name):
    parent = ASSETS / "Checkpoints" / name
    base = parent / "base"
    dest = parent / "expanded-norm-init"
    model_code = ROOT / "Model" / name / "expanded-init" / "modeling_ouro.py"
    if dest.exists():
        if not json.loads((dest / "config.json").read_text()).get("independent_loop_norms"):
            raise ValueError(f"Existing {dest} has a shared exit norm")
        if (dest / model_code.name).read_bytes() != model_code.read_bytes():
            raise ValueError(f"Existing {dest} uses different model code")
        return
    cfg = json.loads((base / "config.json").read_text())
    if cfg["total_ut_steps"] != 4:
        raise ValueError("Expected the released four-loop Ouro Base")
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        out = Path(tmp) / "init"
        out.mkdir()
        for path in base.iterdir():
            if (path.is_file() and path.suffix in {".txt", ".jinja", ".model", ".json", ".py"}
                    and path.name not in {"config.json", "modeling_ouro.py", "model.safetensors.index.json"}):
                shutil.copy2(path, out / path.name)
        shutil.copy2(model_code, out / model_code.name)
        cfg["independent_loop_norms"] = True
        (out / "config.json").write_text(json.dumps(cfg, indent=2))
        write_weights(base, out, cfg["num_hidden_layers"], cfg["total_ut_steps"])
        out.rename(dest)


def probe(path, ids, expanded):
    from transformers import AutoModelForCausalLM

    net, info = AutoModelForCausalLM.from_pretrained(
        path, trust_remote_code=True, local_files_only=True, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(info)
    net = net.eval().to(ids.device)
    if expanded:
        norms = [*net.model.loop_norms, net.model.norm]
        assert len(norms) == len({m.weight.data_ptr() for m in norms}) == 4
        assert all(torch.equal(m.weight, norms[0].weight) for m in norms)
    with torch.inference_mode():
        _, hidden, _ = net.model(input_ids=ids, use_cache=False)
        assert len(hidden) == 4
        logits = [net.lm_head(x).float().cpu() for x in hidden]
    return logits, len(net.model.layers), sum(p.numel() for p in net.parameters())


def verify(name):
    root = ASSETS / "Checkpoints" / name
    dest = root / "expanded-norm-init"
    question = json.loads((ASSETS / "Data/eval/aime26/ouro.json").read_text())[0]
    ids = torch.tensor([question["prompt_token_ids"]], device="cuda")
    base, _, _ = probe(root / "base", ids, False)
    torch.cuda.empty_cache()
    expanded, layers, parameters = probe(dest, ids, True)
    logits_delta = []
    prob_delta = []
    for original, unrolled in zip(base, expanded):
        logits_delta.append((original - unrolled).abs().max().item())
        prob_delta.append((original.softmax(-1) - unrolled.softmax(-1)).abs().max().item())
        if not torch.equal(original, unrolled):
            raise ValueError(f"Exit {len(logits_delta)} max logit difference: {logits_delta[-1]}")
    info = dict(
        model=name, base=str(root / "base"), init=str(dest), physical_layers=layers,
        expanded_parameters=parameters, loop_norm_shared=False, exit_norms=4,
        question_index=question["question_index"], positions=ids.numel(), vocabulary=base[-1].size(-1),
        dtype="BF16", device=torch.cuda.get_device_name(), per_exit_max_logit_delta=logits_delta,
        per_exit_max_probability_delta=prob_delta, max_abs_logit_difference=max(logits_delta),
        max_abs_probability_difference=max(prob_delta),
    )
    marker = dest / "INIT_EQUIVALENT.json"
    tmp = marker.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(marker)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "verify"))
    parser.add_argument("tag", choices=NAMES)
    args = parser.parse_args()
    (prepare if args.phase == "prepare" else verify)(NAMES[args.tag])
