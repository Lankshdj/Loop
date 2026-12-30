"""Unroll the released 22-layer model and verify the full and cached probes."""

import argparse
import os
import shutil
import tempfile
import gc, json, re, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_DIR = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("LOOP_ROOT", MODEL_DIR.parents[1])).resolve()
PARENT = ASSETS / "Checkpoints" / MODEL_DIR.name
source = PARENT / "base"


def expand(out):
    config = json.loads((source / "config.json").read_text())
    if config["num_hidden_layers"] != 22 or config["num_loops"] != 2:
        raise ValueError("Expected the 22-layer, two-pass Nanbeige base")
    config["untied_decoder_visits"] = 44
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for f in (MODEL_DIR / "expanded-init").glob("*.py"):
        shutil.copy2(f, out / f.name)
    for name in ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json"):
        shutil.copy2(source / name, out / name)
    index = {}
    with safe_open(
        str(source / "model.safetensors"), framework="pt", device="cpu"
    ) as src:
        groups = {}
        for k in src.keys():
            m = re.match(r"model\.(layers|ngram_layer_fusion)\.(\d+)\.(.*)", k)
            if m:
                for v in range(2):
                    i = int(m[2]) + v * 22
                    groups.setdefault("block-" + str(i), {})[
                        f"model.{m[1]}.{i}.{m[3]}"
                    ] = k
            elif k.startswith("model.norm."):
                for v in range(2):
                    groups.setdefault("norm-" + str(v), {})[
                        k.replace("model.norm.", f"model.norm.{v}.")
                    ] = k
            else:
                groups.setdefault("shared", {})[k] = k
        for i, g in enumerate(groups.values()):
            name = f"model-{i:05d}.safetensors"
            save_file(
                {k: src.get_tensor(orig) for k, orig in g.items()},
                str(out / name),
                metadata={"format": "pt"},
            )
            index.update(dict.fromkeys(g, name))
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": index})
    )


def verify(d, out, probe_only=False):
    cases = {r["index"]: r for r in map(json.loads, (d / "dapo1000.jsonl").open())}
    answers = [
        r
        for f in (d / "results/Nanbeige4.2-3B-Base/dapo1000").glob("*.jsonl")
        for r in map(json.loads, f.open())
    ]
    r = next(
        r for r in sorted(answers, key=lambda r: r["q"]) if 60 < len(r["text"]) < 600
    )
    msgs = cases[r["q"]]["messages"]
    prompt = msgs[0]["content"] + "\n\nQuestion: " + msgs[1]["content"] + "\nAnswer:"
    tok = AutoTokenizer.from_pretrained(source, use_fast=False, local_files_only=True)
    tokens = tok.encode(prompt + r["text"], add_special_tokens=False)
    if r["q"] != 1 or len(tokens) != 488:
        raise ValueError(
            "Historical equivalence probe requires DAPO sample 1 with 488 tokens"
        )
    if probe_only:
        print("Validated probe", r["q"], len(tokens))
        return
    ids = torch.tensor([tokens], device="cuda")
    report = {
        "sample_index": r["q"],
        "tokens": ids.shape[1],
        "dtype": "BF16",
        "attention": "sdpa",
    }

    def run(path):
        model, info = AutoModelForCausalLM.from_pretrained(
            path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            output_loading_info=True,
        )
        assert not any(
            info.get(k)
            for k in (
                "missing_keys",
                "unexpected_keys",
                "mismatched_keys",
                "error_msgs",
            )
        ), info
        model.eval()
        report["parameters_" + path.name] = sum(p.numel() for p in model.parameters())
        if path == out:
            for a, b in zip(model.model.layers[:22], model.model.layers[22:]):
                for x, y in zip(a.parameters(), b.parameters()):
                    assert x.data_ptr() != y.data_ptr() and torch.equal(x, y)
        with torch.inference_mode():
            y = model(ids, use_cache=False).logits.cpu()
            pre = model(ids[:, :-1], use_cache=True)
            z = model(
                ids[:, -1:], past_key_values=pre.past_key_values, use_cache=True
            ).logits.cpu()
        return y, z

    a = run(source)
    gc.collect()
    torch.cuda.empty_cache()
    b = run(out)
    for tag, x, y in zip(["full", "cached"], a, b):
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        report[tag] = {
            "logits_exact": torch.equal(x, y),
            "max_probability_delta": (x.softmax(-1) - y.softmax(-1)).abs().max().item(),
        }
    assert all(report[k]["logits_exact"] for k in ["full", "cached"]), report
    (out / "EQUIVALENT.tmp").write_text(json.dumps(report, indent=2))
    (out / "EQUIVALENT.tmp").rename(out / "EQUIVALENT.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-dir", type=Path, default=ASSETS / "Data/dapo")
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    dest = PARENT / "expanded-init"
    verify(args.probe_dir, dest, True)
    if not args.probe_only:
        if dest.exists():
            raise FileExistsError(f"Refusing to overwrite {dest}")
        with tempfile.TemporaryDirectory(dir=PARENT) as tmp:
            stage = Path(tmp) / "expanded-init"
            stage.mkdir()
            expand(stage)
            verify(args.probe_dir, stage)
            stage.rename(dest)
