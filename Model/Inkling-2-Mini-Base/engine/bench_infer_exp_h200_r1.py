#!/usr/bin/env python3
"""H200 SM90 Expanded (48 Independent Physical Layers, ~51.8B) Inference Round 1:
  Builds the authentic unrolled Inkling-2-Mini-Base Expanded HF model:
    - layers[0..5] (prelude), layers[6..17] (pass 0), independent_layers[0] (pass 1),
      independent_layers[1] (pass 2), layers[18..23] (postlude), plus extra_message (pass 2).
    - Verifies 48 truly distinct unaliased weight allocations in VRAM (zero tensor sharing!).
  Runs 4 tracks in parallel on 4x H200-SXM-141GB:
    - baseline_bf16 : Native HF eager expanded BF16 on 1x H200 (apples-to-apples baseline)
    - fp8_blk128    : R4 Mega-Fused + Hopper TC GQA=3 + DeepSeek-V3 [128,128] FP8 W8A8 MoE (~55 GiB weights, ~81 GiB free KV!)
    - w8            : R4 Mega-Fused + Hopper TC GQA=3 + INT8 W8A16 MoE (~55 GiB weights)
    - bf16          : R4 Mega-Fused + Hopper TC GQA=3 + Zero-Quant Lossless BF16 on 1x H200 (~96 GiB weights, ~41 GiB free KV!)
  Quality Gate (every optimized track):
    - 16/16 exact greedy parity vs ref_hf.pt (init equivalence to shared Inkling-2-Mini-Base)
    - 16K & 32K Needle-in-a-Haystack through CUDA Graph
    - 6-run repeated median on hero shapes + 20s sustained soak + torch.profiler breakdown!
"""
import argparse
import copy
import gc
import json
import statistics
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import ink2_paths as _ink2p
_ink2p.setup_sys_path()

from transformers.models import inkling2_loop
LOCAL_TEXT = str(_ink2p.LOCAL_TEXT_DIR)
if LOCAL_TEXT not in inkling2_loop.__path__:
    inkling2_loop.__path__.insert(0, LOCAL_TEXT)
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

WORK = _ink2p.WORK
RES = WORK / "results" / "infer_r1"
RES.mkdir(parents=True, exist_ok=True)
SHARED_WORK = _ink2p.SHARED_H200_DIR
TEXT_INIT = _ink2p.TEXT_INIT
BASE_RAW = _ink2p.BASE_RAW
REF_PATH = _ink2p.REF_PATH


def all_expanded_layers(model):
    layers = list(model.model.layers)
    replay = getattr(model.model, "independent_layers", None)
    if replay is not None:
        for grp in replay:
            layers.extend(grp)
    return layers


def build_expanded_hf_model(mode: str, tuned_cfgs: dict | None):
    """Build 48-layer expanded Inkling2LoopForCausalLM with minimal peak host RAM and 0 weight aliasing."""
    from bench_infer_h200_r3 import H200R3MoE
    from bench_infer_h200_r4 import H200R4MoE

    model = Inkling2LoopForCausalLM.from_pretrained(
        TEXT_INIT, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    model.gradient_checkpointing_disable()

    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)

    if mode in ("fp8_blk128", "w8"):
        # Quantize base 24 layers BEFORE deepcopy so host RAM stays ~52 GB instead of ~105 GB!
        # deepcopy creates brand-new independent tensors for pass 1 & pass 2 (verified via data_ptr!).
        for layer in model.model.layers:
            orig = layer.mlp.experts
            layer.mlp.experts = H200R3MoE(orig, mode=mode, tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap)
            del orig
        gc.collect()

    model.model.independent_layers = nn.ModuleList(
        [copy.deepcopy(model.model.layers[6:18]) for _ in range(2)]
    )
    model.model.extra_message = copy.deepcopy(model.model.message_input)
    assert len(all_expanded_layers(model)) == 48
    assert len({id(g[0].self_attn) for g in [model.model.layers[6:18], *model.model.independent_layers]}) == 3

    if mode == "bf16":
        for layer in all_expanded_layers(model):
            orig = layer.mlp.experts
            layer.mlp.experts = H200R3MoE(orig, mode="bf16", tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap)
            del orig
        gc.collect()

    if mode in ("fp8_blk128", "w8", "bf16"):
        for layer in all_expanded_layers(model):
            exp = layer.mlp.experts
            exp.tuned_cfgs = tuned_cfgs
            exp._run_chunk = types.MethodType(H200R4MoE._run_chunk, exp)

    return model


def install_expanded_h200_r4_patches(model, mode: str, tuned_cfgs: dict):
    """Apply R3 Mega-Fusions + R4 Hopper TC GQA=3 Attention across ALL 48 expanded layers + extra_message."""
    import bench_infer_h200_r3 as r3_mod
    import bench_infer_h200_r4 as r4_mod
    import nemo_automodel.components.models.inkling2.triton_attention as ta

    # Reuse already-built H200R3MoE across all 48 layers when invoking r4_mod.install_h200_r4_patches
    orig_cls = r3_mod.H200R3MoE
    def _reuse_if_ready(orig_experts, *args, **kwargs):
        if isinstance(orig_experts, orig_cls):
            return orig_experts
        return orig_cls(orig_experts, *args, **kwargs)

    r3_mod.H200R3MoE = _reuse_if_ready
    try:
        r4_mod.install_h200_r4_patches(model, mode=mode, tuned_cfgs=tuned_cfgs)
    finally:
        r3_mod.H200R3MoE = orig_cls

    # Re-bind R4 MoE _run_chunk on ALL 48 layers (since r4_mod only looped model.model.layers!)
    for layer in all_expanded_layers(model):
        exp = layer.mlp.experts
        exp.tuned_cfgs = tuned_cfgs
        exp._run_chunk = types.MethodType(r4_mod.H200R4MoE._run_chunk, exp)

    ta._LAUNCH["forward"] = (128, 64, 8, 3)

    # Override fast_forward to dispatch pass 1 -> independent_layers[0] + message_input
    # and pass 2 -> independent_layers[1] + extra_message (100% match to modeling_inkling2_loop.py!).
    def fast_expanded_model_forward(self, input_ids, position_ids, cache):
        inputs_embeds = self.embed_tokens(input_ids)
        ls = self.config.loop_layer_index_start
        le = self.config.loop_layer_index_end
        n_loop = le - ls
        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
        kw = dict(attention_mask=None, relative_distance=None, conv_mask=None, cache=cache, position_ids=position_ids)

        for layer in self.layers[:ls]:
            nh = layer(hidden_states, block_states, **kw)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = nh

        pre_h, pre_b = hidden_states, block_states
        n_pre = pre_b.shape[-2]

        for layer in self.layers[ls:le]:
            nh = layer(hidden_states, block_states, **kw)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = nh

        replay = self.independent_layers
        for loop_idx in range(1, self.config.loop_num_passes):
            prev_b = block_states[..., n_pre + 1 :, :]
            prev_h = hidden_states
            hidden_states, block_states = pre_h, pre_b
            cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * n_loop - ls
            group = replay[loop_idx - 1]
            msg_fn = self.extra_message if loop_idx == 2 else self.message_input
            for li, layer in enumerate(group):
                msgs = msg_fn(prev_b, prev_h, li)
                nh = layer(hidden_states, block_states, msgs, cache_offset=cache_offset, **kw)
                if layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
                hidden_states = nh

        for layer in self.layers[le:]:
            nh = layer(hidden_states, block_states, **kw)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = nh

        hidden_states = self.final_input(block_states, hidden_states)[0]
        return self.norm(hidden_states).to(inputs_embeds.dtype)

    model.model.fast_forward = types.MethodType(fast_expanded_model_forward, model.model)


def run_baseline_eager():
    """Honest single-H200 native HF eager BF16 Expanded baseline (mirrors eval_trained_ink2b.py without 2-GPU ping-pong)."""
    from bench_infer_r4 import SingleGpuTelemetry, load_real_tokens

    slot_name = "exp_h200_r1_baseline_bf16"
    t0 = time.perf_counter()
    model = build_expanded_hf_model("baseline_bf16", None)
    model.cuda()
    load_sec = time.perf_counter() - t0
    w_ptrs = {l.mlp.experts.gate_up_proj.data_ptr() for l in all_expanded_layers(model)}
    assert len(w_ptrs) == 48, f"Expected 48 distinct expert weights, got {len(w_ptrs)}"
    weight_gib = round(torch.cuda.memory_allocated() / 2**30, 2)
    print(f"[{slot_name}] Loaded 48 distinct expanded layers in {load_sec:.2f}s, weights={weight_gib} GiB", flush=True)

    # Verify step-0 init parity vs ref_hf.pt (shared Inkling-2-Mini-Base)
    ref = torch.load(REF_PATH, map_location="cpu", weights_only=False)
    prompt_ids = load_real_tokens(256).unsqueeze(0).cuda()
    ref_logits = ref["step_logits"]
    ref_gen = ref["greedy_toks"]
    with torch.no_grad():
        out = model(input_ids=prompt_ids, use_cache=True)
        lg0 = out.logits[0, -1].float().cpu()
        cache = out.cache
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        gen_ids = [int(nxt.item())]
        step_lgs = [lg0]
        for s in range(1, len(ref_gen)):
            out = model(input_ids=nxt, cache=cache, use_cache=True)
            step_lgs.append(out.logits[0, -1].float().cpu())
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            gen_ids.append(int(nxt.item()))
        del cache, out
    kls = []
    for l_ref, l_got in zip(ref_logits, step_lgs):
        v = min(l_ref.shape[-1], l_got.shape[-1])
        p = F.softmax(l_ref[:v].float(), dim=-1)
        q = F.softmax(l_got[:v].float(), dim=-1)
        kls.append(float((p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum().item()))
    match_pref = 0
    for a, b in zip(ref_gen, gen_ids):
        if a == b:
            match_pref += 1
        else:
            break
    parity = {
        "mean_kl": round(statistics.mean(kls), 8),
        "max_kl": round(max(kls), 8),
        "exact_greedy_16": (match_pref == len(ref_gen)),
        "greedy_match_prefix": match_pref,
    }
    print(f"[{slot_name}] BASELINE PARITY: {json.dumps(parity)}", flush=True)

    cases = [
        (1, 512, 16),
        (1, 4096, 16),
        (1, 16384, 16),
        (1, 32768, 16),
        (16, 512, 16),
        (64, 512, 16),
        (16, 16384, 8),
        (8, 32768, 8),
    ]
    results = {}
    for B, L, G in cases:
        cname = f"b{B}_p{L}_g{G}_eager"
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            inp = torch.randint(100, 10000, (B, L), device="cuda", dtype=torch.long)
            with torch.no_grad():
                torch.cuda.synchronize()
                t_pre0 = time.perf_counter()
                out = model(input_ids=inp, use_cache=True)
                torch.cuda.synchronize()
                prefill_sec = time.perf_counter() - t_pre0
                cache = out.cache
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                for _ in range(2):
                    out = model(input_ids=nxt, cache=cache, use_cache=True)
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                torch.cuda.synchronize()
                tel = SingleGpuTelemetry(0.2)
                tel.start()
                step_times = []
                t_d0 = time.perf_counter()
                for _ in range(G):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    out = model(input_ids=nxt, cache=cache, use_cache=True)
                    nxt = out.logits[:, -1:, :].argmax(dim=-1)
                    e1.record()
                    torch.cuda.synchronize()
                    step_times.append(e0.elapsed_time(e1) / 1000.0)
                dec_sec = time.perf_counter() - t_d0
                tel_stats = tel.stop()
                peak_gib = torch.cuda.max_memory_allocated() / 2**30
                del cache, out, inp, nxt
            med = statistics.median(step_times)
            rec = {
                "B": B, "L": L, "G": G,
                "prefill_tps": round((B * L) / prefill_sec, 1),
                "prefill_sec": round(prefill_sec, 3),
                "decode_tps_burst": round((B * G) / dec_sec, 1),
                "decode_tps_med": round(B / med, 1),
                "decode_ms_med": round(med * 1000.0, 2),
                "peak_gib": round(peak_gib, 2),
                **tel_stats,
            }
            results[cname] = rec
            print(f"[{slot_name}] {cname}: {json.dumps(rec)}", flush=True)
        except Exception as e:
            results[cname] = {"error": str(e)[:220]}
            print(f"[{slot_name}] {cname} ERR: {e}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    out_path = RES / f"{slot_name}.json"
    out_path.write_text(json.dumps({
        "slot": slot_name, "mode": "baseline_bf16", "load_sec": round(load_sec, 2),
        "weight_gib": weight_gib, "distinct_expert_layers": 48,
        "parity": parity, "cases": results,
    }, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {out_path}", flush=True)


def run_optimized_slot(mode: str):
    from bench_infer_h200_r3 import R3H200Runner
    from bench_infer_h200_r4 import run_soak_test

    slot_name = f"exp_h200_r1_{mode}"
    raw_tune = json.loads(_ink2p.resolve_moe_tune_json(mode).read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}

    t0 = time.perf_counter()
    model = build_expanded_hf_model(mode, tuned_cfgs)
    install_expanded_h200_r4_patches(model, mode=mode, tuned_cfgs=tuned_cfgs)
    model.cuda()
    load_sec = time.perf_counter() - t0

    layers48 = all_expanded_layers(model)
    w1_ptrs = {l.mlp.experts.w1.data_ptr() for l in layers48}
    qkv_ptrs = {l.self_attn._w_qkv_rsg.data_ptr() for l in layers48}
    assert len(w1_ptrs) == 48, f"MoE weight aliasing detected: {len(w1_ptrs)} != 48"
    assert len(qkv_ptrs) == 48, f"Attn weight aliasing detected: {len(qkv_ptrs)} != 48"
    weight_gib = round(torch.cuda.memory_allocated() / 2**30, 2)
    print(f"[{slot_name}] Loaded 48 DISTINCT expanded layers in {load_sec:.2f}s, VRAM weights={weight_gib} GiB", flush=True)

    runner = R3H200Runner(model)
    pm = runner.run_parity_and_needles()
    print(f"[{slot_name}] PARITY + 16K/32K NEEDLES: {json.dumps(pm)}", flush=True)
    assert pm["exact_greedy_16"], f"Failed 16/16 exact greedy: {pm}"
    assert pm["needle_16k_pass"] and pm["needle_32k_pass"], f"Failed needle gate: {pm}"

    if mode in ("fp8_blk128", "w8"):
        cases = [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, True),
            (32, 512, 64, False),
            (64, 512, 64, True),
            (128, 512, 64, True),
            (256, 512, 64, True),
            (384, 512, 64, True),
            (512, 512, 64, True),
            (64, 4096, 32, True),
            (16, 16384, 32, True),
            (8, 32768, 32, True),
            (16, 32768, 32, True),
            (32, 32768, 32, True),
        ]
    else:
        cases = [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, True),
            (32, 512, 64, False),
            (64, 512, 64, True),
            (128, 512, 64, True),
            (256, 512, 64, True),
            (32, 4096, 32, True),
            (16, 16384, 32, True),
            (8, 32768, 32, True),
            (16, 32768, 32, True),
        ]

    results = {}
    for B, L, G, rec_tel in cases:
        cname = f"b{B}_p{L}_g{G}_cg"
        try:
            r = runner.bench_case(B, L, G, record_tel=rec_tel)
            results[cname] = r
            print(f"[{slot_name}] {cname}: {json.dumps(r)}", flush=True)
        except Exception as e:
            results[cname] = {"error": str(e)[:220]}
            print(f"[{slot_name}] {cname} ERR: {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    repeat_gate = {}
    hero_pts = [(1, 512, 64), (1, 32768, 64), (8, 32768, 32)]
    if mode in ("fp8_blk128", "w8"):
        hero_pts.extend([(256, 512, 64), (512, 512, 64)])
    else:
        hero_pts.extend([(128, 512, 64), (256, 512, 64)])

    for B, L, G in hero_pts:
        cname = f"b{B}_p{L}_g{G}_cg"
        if "error" in results.get(cname, {}):
            continue
        runs = []
        for _ in range(6):
            r = runner.bench_case(B, L, G, record_tel=False)
            runs.append(r["decode_tps_burst"])
        gk = f"b{B}_p{L}"
        repeat_gate[gk] = {
            "runs_tps": runs,
            "median_tps": round(statistics.median(runs), 1),
            "min_tps": round(min(runs), 1),
            "max_tps": round(max(runs), 1),
        }
        print(f"[{slot_name}] 6-RUN GATE {gk}: median={repeat_gate[gk]['median_tps']} runs={runs}", flush=True)

    soak_B = 128 if mode in ("fp8_blk128", "w8") else 64
    soak = run_soak_test(runner, B=soak_B, L=512, duration_s=20.0)
    print(f"[{slot_name}] SOAK 20s (B={soak_B}): {json.dumps(soak)}", flush=True)

    prof_data = {}
    if mode in ("fp8_blk128", "bf16"):
        prof_shapes = [(1, 512), (256, 512), (8, 32768)] if mode == "fp8_blk128" else [(1, 512), (128, 512)]
        for pB, pL in prof_shapes:
            pk = f"b{pB}_p{pL}"
            try:
                prof_data[pk] = runner.profile_decode_step(pB, pL)
                print(f"[{slot_name}] PROFILE {pk}: {json.dumps(prof_data[pk])}", flush=True)
            except Exception as e:
                prof_data[pk] = {"error": str(e)[:200]}

    out_path = RES / f"{slot_name}.json"
    out_path.write_text(json.dumps({
        "slot": slot_name, "mode": mode, "load_sec": round(load_sec, 2),
        "weight_gib": weight_gib, "distinct_expert_layers": 48, "distinct_attn_layers": 48,
        "parity": pm, "cases": results, "repeat_6run_gate": repeat_gate,
        "soak_20s": soak, "profile": prof_data,
    }, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True, choices=["baseline_bf16", "fp8_blk128", "w8", "bf16"])
    args = ap.parse_args()
    if args.slot == "baseline_bf16":
        run_baseline_eager()
    else:
        run_optimized_slot(args.slot)


if __name__ == "__main__":
    main()
