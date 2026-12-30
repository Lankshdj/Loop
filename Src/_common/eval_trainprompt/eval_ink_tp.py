#!/usr/bin/env python3
"""Unified R5 atomic work-stealing train-prompt evaluator for Inkling-2-Mini-Base (Shared AND Expanded).

Supports:
  - --mode expanded : 48 independent physical layers (51.26B, W8A16 ~53.8 GiB, B=24 default)
  - --mode shared   : 24 physical layers looped 3x on core 6..17 (26.07B, zero-copy MoE weight sharing
                      across pass 0/1/2 -> W8A16 ~28.5 GiB, B=36 default, 100% bit-exact to native Shared!)

ALWAYS uses the exact verbatim training prompt loaded from Config/prompts/inkling_prompt.json.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import gc
import json
import os
import random
import signal
import socket
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
R5_DIR = REPO_ROOT / "Model/Inkling-2-Mini-Base/engine"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R5_DIR))

import ink2_paths as _ink2p  # noqa: E402
_ink2p.setup_sys_path()

from dcp_engine_loader import OFFICIAL_801_EOS, load_expanded_dcp_into_r3_engine  # noqa: E402
from continuous_batch_engine import ExactTopPSampler, ExpandedR5ContinuousBatchEngine, MAX_GLOBAL_LEN  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from common_tp import (  # noqa: E402
    check_output_identity,
    BENCHES, CAP, OUT_ROOT, TEMPERATURE, TOP_P, TOTAL_CASES,
    GroupClaimer, atomic_write_json, build_groups, build_prompt_encoder,
    case_path, count_completed_cases, has_available_work,
)

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_float32_matmul_precision("highest")


def load_shared_dcp_into_r5_engine(ckpt_dir: Path, precision: str = "w8", arch: str = "auto"):
    """Load a 24-layer Shared Automodel DCP checkpoint into the R5 engine with zero-copy MoE sharing."""
    from transformers.models import inkling2_loop
    local_text = str(_ink2p.LOCAL_TEXT_DIR)
    if local_text not in inkling2_loop.__path__:
        inkling2_loop.__path__.insert(0, local_text)
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from nemo_automodel.components.models.inkling2.config import Inkling2LoopConfiguration
    from nemo_automodel.components.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter
    from dcp_to_hf_expanded import convert_released_dict_to_hf
    from bench_infer_exp_a100_compat import (
        clamp_moe_cfgs_for_sm80,
        detect_arch,
        install_expanded_cross_arch_patches,
    )
    from bench_infer_h200_r3 import H200R3MoE
    from bench_infer_h200_r4 import H200R4MoE

    eff_arch = detect_arch(arch)
    if precision == "auto":
        precision = "fp8_blk128" if eff_arch == "sm90" else "w8"
    if eff_arch == "sm80" and precision == "fp8_blk128":
        precision = "w8"

    raw_tune = json.loads(_ink2p.resolve_moe_tune_json(precision).read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}
    if eff_arch == "sm80":
        tuned_cfgs = clamp_moe_cfgs_for_sm80(tuned_cfgs)

    reader = dcp.FileSystemReader(str(ckpt_dir))
    meta = reader.read_metadata().state_dict_metadata
    model_meta = {k: v for k, v in meta.items() if k.startswith("model.")}
    raw_state = {k: torch.empty(tuple(v.size), dtype=v.properties.dtype) for k, v in model_meta.items()}
    dcp.load(raw_state, checkpoint_id=str(ckpt_dir), no_dist=True)
    base_native = {k.removeprefix("model.").replace("._checkpoint_wrapped_module", ""): v for k, v in raw_state.items()}
    del raw_state
    gc.collect()

    assert not any(k.startswith("layers.24.") or k.startswith("extra_message.") for k in base_native), (
        f"Checkpoint {ckpt_dir} looks like Expanded, not Shared!"
    )

    am_cfg = Inkling2LoopConfiguration.from_pretrained(str(_ink2p.BASE_RAW))
    am_cfg.quantization_config = None
    if hasattr(am_cfg.text_config, "quantization_config"):
        am_cfg.text_config.quantization_config = None
    adapter = Inkling2StateDictAdapter(am_cfg.text_config)
    unpadded_vocab = int(getattr(am_cfg.text_config, "unpadded_vocab_size", 200058))

    rel_base = adapter.to_hf(base_native)
    del base_native
    hf_sd = convert_released_dict_to_hf(rel_base, unpadded_vocab_size=unpadded_vocab, dtype=None)
    del rel_base

    # Mirror layers[6..17] -> independent_layers.{0,1}.{0..11} and message_input -> extra_message
    # (zero-copy tensor references on CPU -> 0 extra host RAM; MoE experts will be shared on GPU too!)
    for ck, cv in list(hf_sd.items()):
        if ck.startswith("model.layers."):
            parts = ck.split(".")
            li = int(parts[2])
            if 6 <= li < 18:
                sub = ".".join(parts[3:])
                for pass_idx in (0, 1):
                    hf_sd[f"model.independent_layers.{pass_idx}.{li - 6}.{sub}"] = cv
        elif ck.startswith("model.message_input."):
            hf_sd[ck.replace("model.message_input.", "model.extra_message.", 1)] = cv

    hf_cfg = Inkling2LoopTextConfig.from_pretrained(str(_ink2p.TEXT_INIT))
    hf_cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = Inkling2LoopForCausalLM(hf_cfg)
        model.model.independent_layers = nn.ModuleList([copy.deepcopy(model.model.layers[6:18]) for _ in range(2)])
        model.model.extra_message = copy.deepcopy(model.model.message_input)

    missing, unexpected = model.load_state_dict(hf_sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"Shared DCP load mismatch on {ckpt_dir}: missing={missing[:10]}, unexpected={unexpected[:10]}")
    del hf_sd
    gc.collect()

    # Quantize ONLY the 24 unique layers on GPU, then point independent_layers.{0,1} MoE experts to layers[6..17]
    # (zero-copy MoE sharing -> ~28.5 GiB total GPU weights instead of 53.8 GiB, bit-exact to native Shared!)
    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)
    for layer in model.model.layers:
        orig = layer.mlp.experts
        orig.to("cuda", non_blocking=False)
        exp = H200R3MoE(orig, mode=precision, tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap)
        exp._run_chunk = types.MethodType(H200R4MoE._run_chunk, exp)
        layer.mlp.experts = exp
        del orig

    for pass_idx in (0, 1):
        for j in range(12):
            old_e = model.model.independent_layers[pass_idx][j].mlp.experts
            model.model.independent_layers[pass_idx][j].mlp.experts = model.model.layers[6 + j].mlp.experts
            del old_e

    torch.cuda.empty_cache()
    gc.collect()

    model.eval()
    model.cuda()
    install_expanded_cross_arch_patches(model, mode=precision, tuned_cfgs=tuned_cfgs, arch=eff_arch)
    gc.collect()
    torch.cuda.empty_cache()

    # Structural assertions: MoE experts truly shared, dense/attn wrappers distinct and equal
    assert model.model.independent_layers[0][0].mlp.experts is model.model.layers[6].mlp.experts
    assert model.model.independent_layers[1][0].mlp.experts is model.model.layers[6].mlp.experts
    assert model.model.independent_layers[0][0].self_attn is not model.model.layers[6].self_attn
    assert torch.equal(model.model.independent_layers[0][0].self_attn._w_qkv_rsg, model.model.layers[6].self_attn._w_qkv_rsg)
    assert torch.equal(model.model.extra_message.query, model.model.message_input.query)

    print(
        f"[eval_engine shared] Ready: arch={eff_arch}, precision={precision}, "
        f"weights={torch.cuda.memory_allocated()/2**30:.2f} GiB (MoE 3x shared)",
        flush=True,
    )
    return model, eff_arch, precision


def load_base_hf_into_r5_engine(ckpt_dir: Path, precision: str = "w8", arch: str = "auto"):
    """Load pre-SFT Inkling-2-Mini-Base text-init HF weights into the R5 engine (zero-copy 3x shared MoE)."""
    from transformers.models import inkling2_loop
    local_text = str(_ink2p.LOCAL_TEXT_DIR)
    if local_text not in inkling2_loop.__path__:
        inkling2_loop.__path__.insert(0, local_text)
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from bench_infer_exp_a100_compat import (
        clamp_moe_cfgs_for_sm80,
        detect_arch,
        install_expanded_cross_arch_patches,
    )
    from bench_infer_h200_r3 import H200R3MoE
    from bench_infer_h200_r4 import H200R4MoE

    eff_arch = detect_arch(arch)
    if precision == "auto":
        precision = "fp8_blk128" if eff_arch == "sm90" else "w8"
    if eff_arch == "sm80" and precision == "fp8_blk128":
        precision = "w8"

    raw_tune = json.loads(_ink2p.resolve_moe_tune_json(precision).read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}
    if eff_arch == "sm80":
        tuned_cfgs = clamp_moe_cfgs_for_sm80(tuned_cfgs)

    hf_cfg = Inkling2LoopTextConfig.from_pretrained(str(ckpt_dir))
    hf_cfg._attn_implementation = "eager"
    model = Inkling2LoopForCausalLM.from_pretrained(str(ckpt_dir), config=hf_cfg, dtype=torch.bfloat16)
    model.model.independent_layers = nn.ModuleList([copy.deepcopy(model.model.layers[6:18]) for _ in range(2)])
    model.model.extra_message = copy.deepcopy(model.model.message_input)

    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)
    for layer in model.model.layers:
        orig = layer.mlp.experts
        orig.to("cuda", non_blocking=False)
        exp = H200R3MoE(orig, mode=precision, tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap)
        exp._run_chunk = types.MethodType(H200R4MoE._run_chunk, exp)
        layer.mlp.experts = exp
        del orig

    for pass_idx in (0, 1):
        for j in range(12):
            old_e = model.model.independent_layers[pass_idx][j].mlp.experts
            model.model.independent_layers[pass_idx][j].mlp.experts = model.model.layers[6 + j].mlp.experts
            del old_e

    model.eval()
    model.cuda()
    install_expanded_cross_arch_patches(model, mode=precision, tuned_cfgs=tuned_cfgs, arch=eff_arch)
    gc.collect()
    torch.cuda.empty_cache()
    return model, eff_arch, precision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "shared", "expanded"], required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--model-key", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--precision", choices=["auto", "w8", "fp8_blk128", "bf16"], default="w8")
    ap.add_argument("--kv-dtype", choices=["auto", "int8", "bf16", "fp8"], default="int8")
    ap.add_argument("--batch-size", type=int, default=0, help="0 = auto (36 for base/shared, 24 for expanded)")
    ap.add_argument("--worker-id", type=str, default="")
    ap.add_argument("--reclaim-stale-sec", type=float, default=900.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (OUT_ROOT / args.model_key)
    check_output_identity(out_dir, args.model_key, args.ckpt)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker_id = args.worker_id or f"{os.environ.get('WORKER_ID', 'worker')}_p{os.getpid()}"
    B = int(args.batch_size) if args.batch_size > 0 else (36 if args.mode in ("base", "shared") else 24)

    if not has_available_work(out_dir, reclaim_stale_sec=args.reclaim_stale_sec):
        print(f"[{args.model_key}] worker={worker_id}: no unclaimed work remaining, exiting cleanly.", flush=True)
        return

    groups, q_text = build_groups(BENCHES)
    claimer = GroupClaimer(out_dir, groups, worker_id, reclaim_stale_sec=args.reclaim_stale_sec)
    first = claimer.claim_next_group()
    if first is None:
        print(f"[{args.model_key}] worker={worker_id}: all groups claimed before DCP load, exiting.", flush=True)
        return

    def _on_term(signum, frame):
        claimer.release_unfinished()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_term)

    try:
        tok_path = _ink2p.TOKENIZER_PATH
        tok = Tokenizer.from_file(str(tok_path))
        tok.no_padding()
        tok.no_truncation()
        enc = build_prompt_encoder("inkling", tok_path)

        prompt_cache: dict[tuple[str, int], list[int]] = {}
        max_plen = 0
        for k, qstr in q_text.items():
            pids = enc(qstr)
            max_plen = max(max_plen, len(pids))
            if len(pids) + CAP > MAX_GLOBAL_LEN:
                raise ValueError(f"Inkling prompt overflow on {k}: plen={len(pids)} + {CAP} > {MAX_GLOBAL_LEN}")
            prompt_cache[k] = pids

        release = json.loads((_ink2p.BASE_RAW / "generation_config.json").read_text())
        eos = release["eos_token_id"]
        eos_ids = set(OFFICIAL_801_EOS) | ({eos} if isinstance(eos, int) else set(eos))

        mpath = out_dir / "manifest.json"
        if not mpath.is_file():
            atomic_write_json(mpath, dict(
                model_key=args.model_key, mode=args.mode, checkpoint=str(Path(args.ckpt).resolve()),
                engine=f"{args.mode}_r5_{args.precision}_{args.kv_dtype}kv", prompt_family="inkling", prompt_style="train_exact",
                temperature=TEMPERATURE, top_p=TOP_P, top_k=-1, max_new_tokens=CAP,
                max_global_len=MAX_GLOBAL_LEN, max_prompt_tokens=max_plen, batch_size=B,
                benches=BENCHES, total_cases=TOTAL_CASES,
            ))

        t_ld = time.perf_counter()
        raw_dev = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        gpu_idx = int(raw_dev) if raw_dev.isdigit() else (os.getpid() % 2)
        lock_slots = 4 if args.mode == "shared" else 2
        lock_path = Path(f"/tmp/ink_dcp_load_slot{gpu_idx % lock_slots}.lock")
        with lock_path.open("w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            try:
                if args.mode == "base":
                    model, eff_arch, eff_prec = load_base_hf_into_r5_engine(
                        Path(args.ckpt).resolve(), precision=args.precision, arch="auto"
                    )
                elif args.mode == "shared":
                    model, eff_arch, eff_prec = load_shared_dcp_into_r5_engine(
                        Path(args.ckpt).resolve(), precision=args.precision, arch="auto"
                    )
                else:
                    model, eff_arch, eff_prec = load_expanded_dcp_into_r3_engine(
                        Path(args.ckpt).resolve(), precision=args.precision, arch="auto"
                    )
                gc.collect()
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

        kv_mode = ("int8" if eff_arch == "sm80" else "bf16") if args.kv_dtype == "auto" else args.kv_dtype
        if eff_arch == "sm80" and kv_mode == "fp8":
            kv_mode = "int8"
        print(
            f"[{args.model_key}] worker={worker_id} loaded {args.mode}/{Path(args.ckpt).name} ({eff_arch}, {eff_prec}, kv={kv_mode}) "
            f"in {time.perf_counter()-t_ld:.1f}s, vram={torch.cuda.memory_allocated()/2**30:.2f} GiB",
            flush=True,
        )

        t_cg = time.perf_counter()
        eng = ExpandedR5ContinuousBatchEngine(model, batch_size=B, max_global_len=MAX_GLOBAL_LEN, kv_mode=kv_mode, max_prompt_len=4096)
        sampler = ExactTopPSampler(temperature=TEMPERATURE, top_p=TOP_P, k_fast=128)
        print(
            f"[{args.model_key}] worker={worker_id} captured CUDA Graph (B={B}, max_len={MAX_GLOBAL_LEN}) "
            f"in {time.perf_counter()-t_cg:.1f}s, vram={torch.cuda.memory_allocated()/2**30:.2f} GiB",
            flush=True,
        )

        first_key = (BENCHES[0], 0)
        sc_lg = eng.prefill_into_slot(0, prompt_cache[first_key], prompt_key=None)
        assert torch.isfinite(sc_lg).all().item(), "Startup self-check failed: non-finite logits!"
        sc_top = int(sc_lg.argmax().item())
        print(f"[{args.model_key}] selfcheck PASS top1={sc_top} ({tok.decode([sc_top], skip_special_tokens=False)!r})", flush=True)
        eng.cache.clear_all_conv()
        eng.prefix_hits = eng.prefix_misses = 0
        eng._last_prefix_key = None

        local_pending: list[tuple[str, dict]] = [(first[0], r) for r in first[1]]
        slots: list[dict | None] = [None] * B
        rngs: list[random.Random | None] = [None] * B
        active: list[bool] = [False] * B
        worker_completed = worker_tokens = last_log_toks = 0
        run_t0 = last_log_t = time.perf_counter()

        def finish_case(st: dict):
            nonlocal worker_completed
            r = st["row"]
            ids = st["toks"]
            rec = dict(
                task=r["task"], model=args.model_key, index=int(r["index"]), q=int(r["q"]),
                repeat=int(r["repeat"]), seed=int(r["seed"]), gold=r["gold"],
                text=tok.decode(ids, skip_special_tokens=True), tokens=len(ids),
                prompt_tokens=st["plen"], effective_budget=CAP,
                finish_reason="stop" if ids[-1] in eos_ids else "length", prompt_style="train_exact",
            )
            atomic_write_json(case_path(out_dir, r["task"], r["q"], r["repeat"]), rec)
            claimer.mark_case_done(st["gid"], r["task"], r["q"], r["repeat"])
            worker_completed += 1

        def fill_slot(b: int):
            nonlocal worker_tokens
            while True:
                if not local_pending and not claimer.exhausted:
                    nxt = claimer.claim_next_group()
                    if nxt is not None:
                        gid, rows = nxt
                        local_pending.extend((gid, r) for r in rows)
                if not local_pending:
                    slots[b] = None
                    rngs[b] = None
                    active[b] = False
                    eng.set_slot_next_token(b, 1, 0)
                    return
                gid, r = local_pending.pop(0)
                p_key = (r["task"], int(r["q"]))
                p_ids = prompt_cache[p_key]
                rng = random.Random(int(r["seed"]))
                lg0 = eng.prefill_into_slot(b, p_ids, prompt_key=p_key)
                tok0 = sampler.sample_one(lg0, rng)
                worker_tokens += 1
                st = {"gid": gid, "row": r, "plen": len(p_ids), "toks": [tok0]}
                if tok0 in eos_ids or CAP <= 1:
                    finish_case(st)
                    continue
                slots[b] = st
                rngs[b] = rng
                active[b] = True
                eng.set_slot_next_token(b, tok0, len(p_ids))
                return

        for b in range(B):
            fill_slot(b)

        while any(active):
            lg = eng.step()
            nxt_cpu = sampler.sample_batch(lg, rngs, active).tolist()
            for b in range(B):
                if not active[b]:
                    eng.set_slot_next_token(b, 1, 0)
                    continue
                tid = int(nxt_cpu[b])
                st = slots[b]
                st["toks"].append(tid)
                worker_tokens += 1
                if tid in eos_ids or len(st["toks"]) >= CAP:
                    finish_case(st)
                    fill_slot(b)
                else:
                    eng.set_slot_next_token(b, tid, st["plen"] - 1 + len(st["toks"]))

            now = time.perf_counter()
            if now - last_log_t >= 30.0:
                claimer.touch_active()
                dt_win = now - last_log_t
                dt_tot = now - run_t0
                inst_tps = (worker_tokens - last_log_toks) / max(1e-6, dt_win)
                cum_tps = worker_tokens / max(1e-6, dt_tot)
                act_n = sum(active)
                gdone = count_completed_cases(out_dir, BENCHES)
                print(
                    f"[{args.model_key}] worker={worker_id} done={worker_completed} active={act_n}/{B} "
                    f"global={gdone}/{TOTAL_CASES} inst={inst_tps:.0f}tps cum={cum_tps:.0f}tps pfx_hits={eng.prefix_hits}",
                    flush=True,
                )
                last_log_t = now
                last_log_toks = worker_tokens

        print(
            f"[{args.model_key}] worker={worker_id} FINISHED {worker_completed} cases in {time.perf_counter()-run_t0:.1f}s "
            f"(global={count_completed_cases(out_dir, BENCHES)}/{TOTAL_CASES})",
            flush=True,
        )
    except BaseException:
        claimer.release_unfinished()
        raise


if __name__ == "__main__":
    main()
