#!/usr/bin/env python3
"""Production H200 Batched Evaluator (R3 Engine) for Inkling-2-Mini-Base Expanded (48 Independent Physical Layers, 51.26B).

Upgrades over R2 `eval_expanded_h200.py`:
  1. Uses R3 Mega-Fused Engine (`install_expanded_h200_r3_patches`):
     - Fused dw_k/dw_v into QKV/K/V GEMMs (-96 GEMMs, -96 casts, -96 copies/step)
     - Zero-copy strided MessageGate + fused MessageGate+RMSNorm->BF16 (-96 copies, -96 RMSNorms/step)
     - Low-M fused FP8 [128,128] MoE GEMV (M<=8)
     - Pre-flipped coalesced RPB Hopper TC GQA=3 decode attention + deeper 32K split-K
     - Optional Scale-1.0 FP8 E4M3 KV Cache (`--kv_dtype fp8`) halving KV VRAM & KV HBM traffic
  2. Fixes R2's CUDA Graph warmup sconv-state mutation bug:
     - Captures CUDA Graph ONCE on a reusable `R3CompactStaticCache` BEFORE prefilling any real prompt
     - Zeroes conv_states cleanly before each question's prefill -> 0% sconv history corruption!
  3. 32x faster prefill for same-prompt avg@32 benchmarks (AIME26, HMMT):
     - Prefills the shared prompt ONCE with B=1, then broadcasts K/V/conv states to all B slots!
  4. Reuses captured CUDA Graph + static cache across questions of the same batch size B.
  5. Exact official `Config/evaluation.json` sampling: temperature=1.0, top_p=0.7, top_k=disabled, max_new_tokens=32768
     with exact per-request independent RNG seeds (`torch.Generator.manual_seed(row['seed'])`).
"""
import argparse
import copy
import gc
import json
import sys
import time
import types
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn

import ink2_paths as _ink2p
_ink2p.setup_sys_path()

from evaluate import load_cases, select_shard
from layout import EVALUATION
from native_eval import prompt_renderer

BASE_RAW = _ink2p.BASE_RAW
INK_CHAT_BASE = _ink2p.INK_CHAT_BASE
TEXT_INIT = _ink2p.TEXT_INIT
SHARED_WORK = _ink2p.SHARED_H200_DIR
BENCHES = ("aime26", "hmmt_feb_2025", "hmmt_nov_2025", "hmmt_feb_2026", "imo", "diamond")
OFFICIAL_801_EOS = {200006, 199999}  # <|content_model_end_sampling|> (801 SFT) & <|endoftext|>


def load_expanded_dcp_into_r3_engine(ckpt_dir: Path | None, precision: str = "auto", arch: str = "auto"):
    from transformers.models import inkling2_loop
    local_text = str(_ink2p.LOCAL_TEXT_DIR)
    if local_text not in inkling2_loop.__path__:
        inkling2_loop.__path__.insert(0, local_text)
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM, Inkling2LoopTextConfig
    from nemo_automodel.components.models.inkling2.config import Inkling2LoopConfiguration
    from nemo_automodel.components.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter
    from bench_infer_exp_a100_compat import (
        clamp_moe_cfgs_for_sm80,
        detect_arch,
        install_expanded_cross_arch_patches,
    )
    from bench_infer_exp_h200_r1 import all_expanded_layers, build_expanded_hf_model
    from bench_infer_h200_r3 import H200R3MoE
    from bench_infer_h200_r4 import H200R4MoE

    eff_arch = detect_arch(arch)
    if precision == "auto":
        precision = "fp8_blk128" if eff_arch == "sm90" else "w8"
    if eff_arch == "sm80" and precision == "fp8_blk128":
        print("[WARN] SM80 (A100) lacks native FP8 Tensor Cores; auto-switching precision fp8_blk128 -> w8 (INT8 W8A16)", flush=True)
        precision = "w8"

    raw_tune = json.loads(_ink2p.resolve_moe_tune_json(precision).read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}
    if eff_arch == "sm80":
        tuned_cfgs = clamp_moe_cfgs_for_sm80(tuned_cfgs)

    if ckpt_dir is None:
        model = build_expanded_hf_model(precision, tuned_cfgs)
    else:
        from dcp_to_hf_expanded import load_expanded_dcp_as_hf
        model = load_expanded_dcp_as_hf(ckpt_dir, BASE_RAW, TEXT_INIT, meta_only=False)
        gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
        up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)
        for layer in all_expanded_layers(model):
            orig = layer.mlp.experts
            orig.to("cuda", non_blocking=False)
            exp = H200R3MoE(orig, mode=precision, tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap)
            exp._run_chunk = types.MethodType(H200R4MoE._run_chunk, exp)
            layer.mlp.experts = exp
            del orig
        torch.cuda.empty_cache()
        gc.collect()

    model.cuda()
    install_expanded_cross_arch_patches(model, mode=precision, tuned_cfgs=tuned_cfgs, arch=eff_arch)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[eval_engine] Ready: arch={eff_arch}, precision={precision}, weights={torch.cuda.memory_allocated()/2**30:.2f} GiB", flush=True)
    return model, eff_arch, precision


def sample_top_p_seeded(logits_bv: torch.Tensor, temperature: float, top_p: float, gens: list[torch.Generator]) -> torch.Tensor:
    B = logits_bv.size(0)
    probs = torch.softmax(logits_bv.float() / max(temperature, 1e-6), dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum = torch.cumsum(sorted_probs, dim=-1)
    remove = (cum - sorted_probs) > top_p
    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.empty((B, 1), device=logits_bv.device, dtype=torch.long)
    for b in range(B):
        idx = torch.multinomial(sorted_probs[b], 1, generator=gens[b])
        out[b, 0] = sorted_idx[b, idx[0]]
    return out


class ReusableCUDAGraphBatchEngine:
    """Holds one static cache + pre-captured CUDA Graph per (B, max_global_len) for zero-overhead reuse & exact sconv state."""

    def __init__(self, model, B: int, max_global_len: int, kv_mode: str):
        from bench_infer_exp_a100_compat import UnifiedStaticCache

        self.model = model
        self.B = B
        self.max_global_len = max_global_len
        self.kv_mode = kv_mode
        self.cache = UnifiedStaticCache(model.config, B, max_global_len=max_global_len, kv_mode=kv_mode)
        self.static_in = torch.ones((B, 1), device="cuda", dtype=torch.long)
        self.static_pos = torch.ones((1, 1), device="cuda", dtype=torch.long)
        self.cache.pos_buf.fill_(1)

        # Initialize all conv_state tensors cleanly & capture CUDA Graph ONCE on dummy state!
        with torch.no_grad():
            _ = model.fast_forward(self.static_in, self.static_pos, self.cache, last_only=True)
            torch.cuda.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_lg = model.fast_forward(self.static_in, self.static_pos, self.cache, last_only=True)
            torch.cuda.synchronize()

    @torch.no_grad()
    def generate_same_prompt(self, prompt_ids: list[int], seeds: list[int], max_new: int, temp: float, top_p: float, eos_ids: set[int]):
        B = len(seeds)
        assert B == self.B, f"Engine batch mismatch: {B} != {self.B}"
        L = len(prompt_ids)
        assert L + max_new + 2 <= self.max_global_len, f"Sequence {L}+{max_new} exceeds cache {self.max_global_len}"

        # Reset conv states cleanly before prefill (zero state leakage from previous question or warmup!)
        for slot_d in self.cache.conv_states:
            for st in slot_d.values():
                st.zero_()

        # 32x faster prefill: run B=1 ONCE into slot 0, then broadcast KV (+ INT8 scales) & conv states to 1..B-1!
        inp1 = torch.tensor(prompt_ids, device="cuda", dtype=torch.long).unsqueeze(0)
        pos1 = torch.arange(L, device="cuda", dtype=torch.long).unsqueeze(0)
        self.cache.b_slice = (0, 1)
        lg1 = self.model.fast_forward(inp1, pos1, self.cache, last_only=True)  # [1, 1, V]
        self.cache.b_slice = None

        if B > 1:
            for slot in range(self.cache.num_slots):
                cap = min(L, self.cache.swa_cap) if self.cache.is_sliding[slot] else L
                self.cache.k_bufs[slot][1:B, :, :cap, :].copy_(self.cache.k_bufs[slot][0:1, :, :cap, :].expand(B - 1, -1, -1, -1))
                self.cache.v_bufs[slot][1:B, :, :cap, :].copy_(self.cache.v_bufs[slot][0:1, :, :cap, :].expand(B - 1, -1, -1, -1))
                if self.cache.is_int8_kv:
                    self.cache.k_scales[slot][1:B, :, :cap].copy_(self.cache.k_scales[slot][0:1, :, :cap].expand(B - 1, -1, -1))
                    self.cache.v_scales[slot][1:B, :, :cap].copy_(self.cache.v_scales[slot][0:1, :, :cap].expand(B - 1, -1, -1))
                for st in self.cache.conv_states[slot].values():
                    st[1:B].copy_(st[0:1].expand(B - 1, -1, -1))

        self.cache.pos_buf.fill_(L - 1)
        lg0 = lg1[:, -1, :].expand(B, -1)

        gens = [torch.Generator(device="cuda").manual_seed(int(sd)) for sd in seeds]
        nxt = sample_top_p_seeded(lg0, temp, top_p, gens)
        toks_out = [[int(nxt[b, 0].item())] for b in range(B)]
        finished = [toks_out[b][0] in eos_ids for b in range(B)]
        self.static_in.copy_(nxt)

        for step in range(1, max_new):
            if all(finished):
                break
            self.static_pos.fill_(L - 1 + step)
            self.cache.pos_buf.fill_(L - 1 + step)
            self.graph.replay()
            nxt = sample_top_p_seeded(self.static_lg[:, -1, :], temp, top_p, gens)
            self.static_in.copy_(nxt)
            nxt_cpu = nxt.squeeze(1).tolist()
            for b in range(B):
                if not finished[b]:
                    t = int(nxt_cpu[b])
                    toks_out[b].append(t)
                    if t in eos_ids:
                        finished[b] = True

        return toks_out, finished

    def close(self):
        del self.graph, self.cache, self.static_lg
        gc.collect()
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="Automodel expanded DCP checkpoint path (latest/ or best/); omit for base")
    ap.add_argument("--arch", choices=["auto", "sm80", "sm90"], default="auto")
    ap.add_argument("--precision", choices=["auto", "fp8_blk128", "w8", "bf16"], default="auto")
    ap.add_argument("--kv_dtype", choices=["auto", "bf16", "fp8", "int8"], default="auto")
    ap.add_argument("--bench", choices=list(BENCHES) + ["all"], default="aime26")
    ap.add_argument("--batch_size", type=int, default=0, help="0=auto (32 on >95GiB H200, 16 on 80GiB A100)")
    ap.add_argument("--max_new_tokens", type=int, default=int(EVALUATION["max_new_tokens"]))
    ap.add_argument("--max_questions", type=int, default=0, help="0=all; >0 limits questions for smoke test")
    ap.add_argument("--out_dir", default=str(_ink2p.DEFAULT_EVAL_OUT_DIR))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    model, eff_arch, eff_prec = load_expanded_dcp_into_r3_engine(
        Path(args.ckpt).resolve() if args.ckpt else None, precision=args.precision, arch=args.arch
    )
    if args.kv_dtype == "auto":
        kv_mode = "int8" if eff_arch == "sm80" else "fp8"
    else:
        kv_mode = args.kv_dtype
    if eff_arch == "sm80" and kv_mode == "fp8":
        print("[WARN] SM80 (A100) prefers INT8 KV over FP8 KV; auto-switching kv_dtype fp8 -> int8", flush=True)
        kv_mode = "int8"
    gpu_mem_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    batch_size = args.batch_size if args.batch_size > 0 else (32 if gpu_mem_gib >= 95.0 else 16)
    print(f"[eval_config] arch={eff_arch} gpu_mem={gpu_mem_gib:.1f}GiB precision={eff_prec} kv={kv_mode} batch_size={batch_size}", flush=True)
    # Match canonical 801 SFT training prompt (Config/prompts/inkling_prompt.json) & EOS={200006, 199999}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(BASE_RAW), trust_remote_code=True)
    _tpl_prefix = json.loads((_ink2p.REPO_ROOT / "Config/prompts/inkling_prompt.json").read_text(encoding="utf-8"))["prefix"]
    def render(body):
        return tok.encode(_tpl_prefix.replace("QQQQUESTION", body.strip()), add_special_tokens=False)
    release = json.loads((BASE_RAW / "generation_config.json").read_text())
    eos = release["eos_token_id"]
    eos_ids = set(OFFICIAL_801_EOS) | ({eos} if isinstance(eos, int) else set(eos))

    engines: dict[tuple[int, int], ReusableCUDAGraphBatchEngine] = {}
    benches = list(BENCHES) if args.bench == "all" else [args.bench]
    for bench in benches:
        out_root = Path(args.out_dir) / bench
        out_root.mkdir(parents=True, exist_ok=True)
        shard_file = out_root / f"shard_{args.shard:03d}_of_{args.shards:03d}.jsonl"
        rows = load_cases("ink", bench)
        my_rows = select_shard("ink", "expanded", bench, rows, args.shard, args.shards)
        done = set()
        if shard_file.is_file():
            for line in shard_file.read_text().splitlines():
                if line.strip():
                    done.add(json.loads(line)["index"])
        todo = [r for r in my_rows if r["index"] not in done]

        by_q = {}
        for r in todo:
            by_q.setdefault(r["q"], []).append(r)

        q_items = sorted(by_q.items())
        if args.max_questions > 0:
            q_items = q_items[: args.max_questions]

        max_p = max((len(render(q_rows[0]["body"])) for _, q_rows in q_items), default=512)
        cap_len = ((max_p + args.max_new_tokens + 63) // 64) * 64

        with shard_file.open("a") as fout:
            for q_id, q_rows in q_items:
                p_ids = render(q_rows[0]["body"])
                for s in range(0, len(q_rows), batch_size):
                    grp = q_rows[s : s + batch_size]
                    B_cur = len(grp)
                    key = (B_cur, cap_len)
                    if key not in engines:
                        for old_e in list(engines.values()):
                            old_e.close()
                        engines.clear()
                        engines[key] = ReusableCUDAGraphBatchEngine(model, B_cur, cap_len, kv_mode)

                    t0 = time.perf_counter()
                    toks_list, fin_list = engines[key].generate_same_prompt(
                        p_ids, [r["seed"] for r in grp],
                        max_new=args.max_new_tokens,
                        temp=EVALUATION["temperature"],
                        top_p=EVALUATION["top_p"],
                        eos_ids=eos_ids,
                    )
                    dt = time.perf_counter() - t0
                    tot_toks = sum(len(x) for x in toks_list)
                    for r, gen_ids, fin in zip(grp, toks_list, fin_list):
                        rec = {
                            "index": r["index"], "q": r["q"], "seed": r["seed"], "task": bench,
                            "gold": r.get("gold", r.get("answer", "")),
                            "response": tok.decode(gen_ids, skip_special_tokens=True),
                            "tokens": len(gen_ids),
                            "finish_reason": "stop" if fin else "length",
                            "batch_sec": round(dt, 2),
                            "precision": eff_prec,
                            "kv_dtype": kv_mode,
                            "arch": eff_arch,
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    print(f"[eval_h200_r3 {bench} q={q_id} B={B_cur} L={len(p_ids)}] toks={tot_toks} sec={dt:.1f}s ({tot_toks/dt:.1f} tok/s)", flush=True)

    for e in engines.values():
        e.close()


if __name__ == "__main__":
    main()
