"""Compare every vocabulary probability on one held-out 801 response at initialization."""
import argparse
import gc
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._pytree import tree_map_only

from sft801.train import RECIPE, ROOT, Rows, load_model


def place_for_inference(model, model_name, variant):
    return model.eval().to(device="cuda:0", dtype=torch.bfloat16)


@torch.inference_mode()
def response_states(args, variant, ids, prefix):
    torch.manual_seed(42)
    model, _ = load_model(argparse.Namespace(model=args.model, variant=variant, source=args.source, init=args.init))
    model = place_for_inference(model, args.model, variant)
    if variant.startswith("glm54"):
        hidden = model(input_ids=ids, use_cache=False, return_hidden=True)
    else:
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
    if model.lm_head.bias is not None:
        raise ValueError("This comparison expects a bias-free vocabulary head")
    states = hidden[0, prefix - 1:-1].contiguous().cpu()
    if not torch.isfinite(states).all():
        raise ValueError(f"Nonfinite hidden states for {variant}")
    return states, model.lm_head.weight.detach().cpu()


@torch.inference_mode()
def compare(args):
    family = "qwen35" if "3.5" in args.model else "qwen3"
    rows = Rows(args.data / family / "test.arrow")
    row = rows.table["source_row"].to_pylist().index(args.source_row)
    ids, prefix = rows.batch(row, "cuda:0")
    positions = ids.shape[1] - prefix
    if positions <= 0:
        raise ValueError("The selected response has no target tokens")
    results = {}
    pairs_to_check = ("loopres", "glm54") if "3.5" in args.model else ("loopres",)
    for shared in pairs_to_check:
        left, head_left = response_states(args, shared, ids, prefix)
        gc.collect()
        torch.cuda.empty_cache()
        right, head_right = response_states(args, shared + "_growth", ids, prefix)
        if left.shape != right.shape or left.shape[0] != positions:
            raise ValueError("Shared and grown outputs differ in shape")
        head_left, head_right = head_left.cuda(0), head_right.cuda(0)
        max_prob, max_logit, differing = 0., 0., 0
        for a, b in zip(left.split(32), right.split(32), strict=True):
            logits_a = F.linear(a.cuda(0), head_left).float()
            logits_b = F.linear(b.cuda(0), head_right).float()
            if not (torch.isfinite(logits_a).all() and torch.isfinite(logits_b).all()):
                raise ValueError(f"Nonfinite vocabulary logits for {shared}")
            delta = (logits_a.softmax(-1) - logits_b.softmax(-1)).abs()
            max_prob = max(max_prob, delta.max().item())
            max_logit = max(max_logit, (logits_a - logits_b).abs().max().item())
            differing += (delta != 0).any(dim=-1).sum().item()
        results[shared] = dict(max_abs_prob=max_prob, max_abs_logit=max_logit, different_prob_positions=differing)
        del head_left, head_right, left, right
        gc.collect()
        torch.cuda.empty_cache()
    return dict(model=args.model, source_row=args.source_row, answer_tokens=positions, pairs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RECIPE["models"], required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/801")
    parser.add_argument("--source-row", type=int, default=25283)
    parser.add_argument("--source", type=Path, help="Native checkpoint override")
    parser.add_argument("--init", type=Path, help="Converted GLM checkpoint override")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = compare(args)
    result = json.dumps(record, indent=2, allow_nan=False)
    print(result, flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")
    if any(row["max_abs_logit"] != 0 or row["different_prob_positions"] != 0 for row in record["pairs"].values()):
        raise SystemExit("Shared and grown outputs differed before training")


if __name__ == "__main__":
    main()
