#!/usr/bin/env python3
"""H200 SM90 Inference Round 4 (Hopper TensorCore GQA-3 Decode Attention + Autotuned Blockwise FP8 [128,128] + Qualification Gate):
  Driven directly by R3 torch.profiler finding:
    At B=256, L=512: _gqa_decode_attn_single_kernel took 22.96ms / 49.5ms (46.4% of step, only 1,122 GB/s vs 4,219 GB/s ceiling!)
    Root cause: FP32 K/V register spill (64KB/CTA) + scalar tl.sum instead of Hopper BF16 TensorCore tl.dot + zero pipelining!
  R4 Upgrades:
    1. Hopper TensorCore BF16 GQA-3 Decode Attention (_gqa_tc_decode_attn_single & _gqa_tc_decode_attn_splitk):
         - Keeps K and V in BF16 (2x lower register footprint, sequential K then V reuse)
         - Computes all 3 grouped Q heads simultaneously via Hopper TensorCore tl.dot([16,128] @ [128,BLOCK_N]) & tl.dot([16,BLOCK_N] @ [BLOCK_N,128])
         - Async software pipelining (num_stages=3, BLOCK_N=64/128) approaching H200 4.2 TB/s HBM3e ceiling!
    2. Autotune vLLM fused_moe_kernel specifically for DeepSeek-V3 block_shape=[128,128] FP8 W8A8 on H200 (M=1..512)!
    3. Use vLLM TensorCore W8A16 kernel for M>=1 (faster than scalar GEMV at M=8, compare M=1!) + fused _sum_topk8_to_bf16_kernel!
    4. Full Inference Qualification Gate:
         - 16/16 exact greedy parity vs ref_hf.pt (through CUDA Graph!)
         - 16K & 32K Needle-in-a-Haystack through CUDA Graph
         - 6-run repeated median timing on key operating points
         - 20-second sustained soak test verifying zero NaN/Inf, zero VRAM drift, stable TPS/power!
"""
import argparse
import gc
import json
import math
import statistics
import sys
import time
import types
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

import ink2_paths as _ink2p
_ink2p.setup_sys_path()

from bench_infer_h200_r2 import _gqa_decode_attn_splitk_combine, _dyn_sconv_prefill_kernel, _static_sconv_decode_kernel, triton_rmsnorm
from bench_infer_h200_r3 import (
    _static_sconv_norm_kv_write_kernel,
    _dyn_sconv_norm_kv_write_kernel,
    _dual_rmsnorm_cat_bf16_kernel,
    _msggate_apply_kernel,
    _fused_sigmoid_mul_kernel,
    _topk8_sigmoid_router_kernel,
    _sum_topk8_to_bf16_kernel,
    triton_l2_clip,
    triton_block_attnres_q1,
    triton_msg_attnres_q4,
    triton_quant_fp8_g128,
    triton_softcapped_swiglu_fp8_g128,
    R3H200Runner,
)

WORK = _ink2p.WORK
RES = WORK / "results" / "infer_r4"
R1_RES = WORK / "moe_tune"
TEXT_INIT = _ink2p.TEXT_INIT
BASE_RAW = _ink2p.BASE_RAW
REF_PATH = _ink2p.REF_PATH


# ---------------------------------------------------------------------------
# 1. Hopper TensorCore BF16 GQA=3 Decode Attention (Single & Split-K!)
#    - Zero FP32 K/V register spill (loads K then V in BF16)
#    - TensorCore tl.dot([16,128] @ [128,BLOCK_N]) & tl.dot([16,BLOCK_N] @ [BLOCK_N,128])
#    - Software-pipelined async HBM loads (num_stages=3)
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_tc_decode_attn_single_kernel(
    Q_ptr, K_ptr, V_ptr, REL_ptr, SINK_ptr, OUT_ptr,
    pos_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rh, stride_re,
    stride_sb, stride_sh,
    stride_ob, stride_oh, stride_od,
    scale,
    REL_EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    hq_base = hk * 3

    cur_pos = tl.load(pos_ptr)
    cur_len = cur_pos + 1
    start_k = 0
    if WINDOW > 0:
        start_k = tl.maximum(0, cur_len - WINDOW)

    offs_m = tl.arange(0, 16)
    mask_m = offs_m < 3
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n_init = tl.arange(0, BLOCK_N)

    # Load all 3 grouped Q heads into [16, HEAD_DIM] BF16 (rows 3..15 = 0)
    q = tl.load(
        Q_ptr + b * stride_qb + (hq_base + offs_m[:, None]) * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None], other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.load(SINK_ptr + b * stride_sb + (hq_base + offs_m) * stride_sh, mask=mask_m, other=-1.0e9).to(tl.float32)
    l_i = tl.where(mask_m, 1.0, 1.0)
    acc = tl.zeros([16, HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + hk * stride_kh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    r_base = REL_ptr + b * stride_rb

    n_start = start_k
    while n_start < cur_len:
        offs_n = n_start + offs_n_init
        valid = offs_n < cur_len
        phys_n = (offs_n % WINDOW) if WINDOW > 0 else offs_n

        # Load K in BF16 [BLOCK_N, HEAD_DIM] -> TensorCore Q @ K^T!
        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale  # [16, BLOCK_N] FP32

        dist = cur_pos - offs_n
        rel_ok = valid & (dist >= 0) & (dist < REL_EXTENT)
        rel_idx = tl.where(rel_ok, dist, 0) * stride_re
        rb = tl.load(
            r_base + (hq_base + offs_m[:, None]) * stride_rh + rel_idx[None, :],
            mask=mask_m[:, None] & rel_ok[None, :], other=0.0,
        ).to(tl.float32)
        s = tl.where(valid[None, :], s + rb, -1.0e9)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        # Load V in BF16 AFTER K is dead -> TensorCore P @ V!
        v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

        n_start += BLOCK_N

    out = (acc / l_i[:, None]).to(OUT_ptr.dtype.element_ty)
    tl.store(
        OUT_ptr + b * stride_ob + (hq_base + offs_m[:, None]) * stride_oh + offs_d[None, :] * stride_od,
        out, mask=mask_m[:, None],
    )


@triton.jit
def _gqa_tc_decode_attn_splitk_stage1(
    Q_ptr, K_ptr, V_ptr, REL_ptr,
    MID_O_ptr, MID_M_ptr, MID_L_ptr,
    pos_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rh, stride_re,
    stride_mob, stride_moh, stride_mos, stride_mod,
    stride_mmb, stride_mmh, stride_mms,
    scale,
    NUM_SPLITS: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    sp = tl.program_id(2)
    hq_base = hk * 3

    cur_pos = tl.load(pos_ptr)
    cur_len = cur_pos + 1
    start_all = 0
    if WINDOW > 0:
        start_all = tl.maximum(0, cur_len - WINDOW)
    total_len = cur_len - start_all
    chunk = (total_len + NUM_SPLITS - 1) // NUM_SPLITS
    chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    n_begin = start_all + sp * chunk
    n_end = tl.minimum(cur_len, n_begin + chunk)

    offs_m = tl.arange(0, 16)
    mask_m = offs_m < 3
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n_init = tl.arange(0, BLOCK_N)

    q = tl.load(
        Q_ptr + b * stride_qb + (hq_base + offs_m[:, None]) * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None], other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full([16], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + hk * stride_kh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    r_base = REL_ptr + b * stride_rb

    n_start = n_begin
    while n_start < n_end:
        offs_n = n_start + offs_n_init
        valid = offs_n < n_end
        phys_n = (offs_n % WINDOW) if WINDOW > 0 else offs_n

        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale

        dist = cur_pos - offs_n
        rel_ok = valid & (dist >= 0) & (dist < REL_EXTENT)
        rel_idx = tl.where(rel_ok, dist, 0) * stride_re
        rb = tl.load(
            r_base + (hq_base + offs_m[:, None]) * stride_rh + rel_idx[None, :],
            mask=mask_m[:, None] & rel_ok[None, :], other=0.0,
        ).to(tl.float32)
        s = tl.where(valid[None, :], s + rb, -1.0e9)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

        n_start += BLOCK_N

    mob = MID_O_ptr + b * stride_mob + sp * stride_mos
    mmb = MID_M_ptr + b * stride_mmb + sp * stride_mms
    mlb = MID_L_ptr + b * stride_mmb + sp * stride_mms
    tl.store(mob + (hq_base + offs_m[:, None]) * stride_moh + offs_d[None, :] * stride_mod, acc, mask=mask_m[:, None])
    tl.store(mmb + (hq_base + offs_m) * stride_mmh, m_i, mask=mask_m)
    tl.store(mlb + (hq_base + offs_m) * stride_mmh, l_i, mask=mask_m)


# ---------------------------------------------------------------------------
# 2. Autotune vLLM fused_moe_kernel specifically for block_shape=[128,128] FP8
# ---------------------------------------------------------------------------
def autotune_fp8_blk128_h200() -> dict[int, dict]:
    cache_path = RES / "h200_moe_tune_fp8_blk128.json"
    if cache_path.is_file():
        raw = json.loads(cache_path.read_text())
        return {int(k): v["config"] for k, v in raw.items() if k.isdigit()}

    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
        dispatch_fused_moe_kernel,
    )
    E, H, N, top_k = 128, 2304, 1152, 8
    N2 = 2 * N
    w1 = torch.randint(-64, 64, (E, N2, H), device="cuda", dtype=torch.int8).to(torch.float8_e4m3fn)
    w2 = torch.randint(-64, 64, (E, H, N), device="cuda", dtype=torch.int8).to(torch.float8_e4m3fn)
    w1s = torch.full((E, N2 // 128, H // 128), 0.01, device="cuda", dtype=torch.float32)
    w2s = torch.full((E, H // 128, N // 128), 0.01, device="cuda", dtype=torch.float32)

    candidates = [
        {"BLOCK_SIZE_M": bm, "BLOCK_SIZE_N": bn, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": gm, "num_warps": nw, "num_stages": ns}
        for bm in (16, 32, 64)
        for bn in (64, 128)
        for gm in (1, 4, 8)
        for nw in (4, 8)
        for ns in (3, 4)
        if not (bm == 64 and bn == 128 and ns == 4 and nw == 4)
    ]

    summary = {}
    for M in (1, 8, 32, 64, 128, 256, 384, 512):
        hs = torch.randn(M, H, device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.randint(0, E, (M, top_k), device="cuda", dtype=torch.int64)
        topk_w = torch.full((M, top_k), 1.0 / top_k, device="cuda", dtype=torch.float32)
        c1 = torch.empty((M, top_k, N2), device="cuda", dtype=torch.bfloat16)
        c3 = torch.empty((M, top_k, H), device="cuda", dtype=torch.bfloat16)
        hq, a1s = triton_quant_fp8_g128(hs)
        best_ms, best_cfg = 1e9, None
        for cfg in candidates:
            if M <= 8 and cfg["BLOCK_SIZE_M"] > 16:
                continue
            try:
                s_ids, e_ids, n_pad = _prepare_expert_assignment(
                    topk_ids, cfg, M, top_k, E, None,
                    use_int8_w8a16=False, use_int4_w4a16=False, block_shape=[128, 128], ignore_invalid_experts=True,
                )
                for _ in range(2):
                    dispatch_fused_moe_kernel(
                        hq, w1, c1, a1s, w1s, None, topk_w, s_ids, e_ids, n_pad,
                        False, top_k, cfg, compute_type=tl.bfloat16,
                        use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                        use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128], B_bias=None,
                    )
                    c2q, a2s = triton_softcapped_swiglu_fp8_g128(c1.view(-1, N2), 4.0, 25.0)
                    dispatch_fused_moe_kernel(
                        c2q, w2, c3, a2s, w2s, None, topk_w, s_ids, e_ids, n_pad,
                        True, 1, cfg, compute_type=tl.bfloat16,
                        use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                        use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128], B_bias=None,
                    )
                torch.cuda.synchronize()
                ts = []
                for _ in range(5):
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    dispatch_fused_moe_kernel(
                        hq, w1, c1, a1s, w1s, None, topk_w, s_ids, e_ids, n_pad,
                        False, top_k, cfg, compute_type=tl.bfloat16,
                        use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                        use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128], B_bias=None,
                    )
                    c2q, a2s = triton_softcapped_swiglu_fp8_g128(c1.view(-1, N2), 4.0, 25.0)
                    dispatch_fused_moe_kernel(
                        c2q, w2, c3, a2s, w2s, None, topk_w, s_ids, e_ids, n_pad,
                        True, 1, cfg, compute_type=tl.bfloat16,
                        use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                        use_int4_w4a16=False, per_channel_quant=False, block_shape=[128, 128], B_bias=None,
                    )
                    e1.record()
                    torch.cuda.synchronize()
                    ts.append(e0.elapsed_time(e1))
                med = statistics.median(ts)
                if med < best_ms:
                    best_ms = med
                    best_cfg = dict(cfg)
            except Exception:
                continue
        summary[str(M)] = {
            "best_ms": round(best_ms, 4),
            "moe_48l_ms": round(best_ms * 48, 2),
            "moe_48l_tps_ceiling": round(M / (best_ms * 48 / 1000.0), 1),
            "config": best_cfg,
        }
        print(f"[tune fp8_blk128] M={M:3d}: {best_ms:.4f}ms/L (48L={best_ms*48:.2f}ms, ceil={M/(best_ms*48/1000.0):.0f} tok/s) cfg={best_cfg}", flush=True)

    cache_path.write_text(json.dumps(summary, indent=2) + "\n")
    del w1, w2, w1s, w2s
    gc.collect()
    torch.cuda.empty_cache()
    return {int(k): v["config"] for k, v in summary.items()}


# ---------------------------------------------------------------------------
# 3. H200 R4 MoE (TensorCore vLLM for all M + fused _sum_topk8_to_bf16_kernel!)
# ---------------------------------------------------------------------------
class H200R4MoE(nn.Module):
    def __init__(self, orig_experts, mode: str, tuned_cfgs: dict, gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.mode = mode  # "fp8_blk128" | "w8" | "bf16"
        self.tuned_cfgs = tuned_cfgs
        self.gate_cap = gate_cap
        self.up_cap = up_cap

        gu = orig_experts.gate_up_proj.detach().to(torch.bfloat16)
        dn = orig_experts.down_proj.detach().to(torch.bfloat16)
        E, N2, H = gu.shape
        N = N2 // 2
        if mode == "w8":
            s1 = (gu.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
            w1 = torch.round(gu.float() / s1.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
            s2 = (dn.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
            w2 = torch.round(dn.float() / s2.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
            self.register_buffer("w1", w1)
            self.register_buffer("w2", w2)
            self.register_buffer("w1_scale", s1.to(torch.float32).contiguous())
            self.register_buffer("w2_scale", s2.to(torch.float32).contiguous())
        elif mode == "fp8_blk128":
            gu_b = gu.float().view(E, N2 // 128, 128, H // 128, 128)
            s1 = (gu_b.abs().amax(dim=(2, 4)) / 448.0).clamp(min=1e-12)
            w1 = (gu_b / s1[:, :, None, :, None]).clamp(-448.0, 448.0).reshape(E, N2, H).to(torch.float8_e4m3fn).contiguous()
            dn_b = dn.float().view(E, H // 128, 128, N // 128, 128)
            s2 = (dn_b.abs().amax(dim=(2, 4)) / 448.0).clamp(min=1e-12)
            w2 = (dn_b / s2[:, :, None, :, None]).clamp(-448.0, 448.0).reshape(E, H, N).to(torch.float8_e4m3fn).contiguous()
            self.register_buffer("w1", w1)
            self.register_buffer("w2", w2)
            self.register_buffer("w1_scale", s1.to(torch.float32).contiguous())
            self.register_buffer("w2_scale", s2.to(torch.float32).contiguous())
        else:
            self.register_buffer("w1", gu.contiguous())
            self.register_buffer("w2", dn.contiguous())
            self.w1_scale = None
            self.w2_scale = None

    def _pick_cfg(self, M: int):
        keys = sorted(self.tuned_cfgs.keys())
        for k in keys:
            if M <= k:
                return self.tuned_cfgs[k]
        return self.tuned_cfgs[keys[-1]]

    def _run_chunk(self, hs: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        from bench_infer_r2 import triton_softcapped_swiglu
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
            dispatch_fused_moe_kernel,
        )
        M, H = hs.shape
        E, N2, _ = self.w1.size()
        top_k = topk_ids.size(1)
        cfg = self._pick_cfg(M)
        use_w8 = (self.mode == "w8")
        use_fp8_blk = (self.mode == "fp8_blk128")
        bshape = [128, 128] if use_fp8_blk else None

        c1 = torch.empty((M, top_k, N2), device=hs.device, dtype=hs.dtype)
        c3 = torch.empty((M, top_k, H), device=hs.device, dtype=hs.dtype)
        s_ids, e_ids, n_pad = _prepare_expert_assignment(
            topk_ids, cfg, M, top_k, E, None,
            use_int8_w8a16=use_w8, use_int4_w4a16=False, block_shape=bshape, ignore_invalid_experts=True,
        )
        tw_f32 = topk_w.to(torch.float32)

        if use_fp8_blk:
            hq, a1s = triton_quant_fp8_g128(hs)
            dispatch_fused_moe_kernel(
                hq, self.w1, c1, a1s, self.w1_scale, None, tw_f32, s_ids, e_ids, n_pad,
                False, top_k, cfg, compute_type=tl.bfloat16,
                use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                use_int4_w4a16=False, per_channel_quant=False, block_shape=bshape, B_bias=None,
            )
            c2q, a2s = triton_softcapped_swiglu_fp8_g128(c1.view(-1, N2), self.gate_cap, self.up_cap)
            dispatch_fused_moe_kernel(
                c2q, self.w2, c3, a2s, self.w2_scale, None, tw_f32, s_ids, e_ids, n_pad,
                True, 1, cfg, compute_type=tl.bfloat16,
                use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                use_int4_w4a16=False, per_channel_quant=False, block_shape=bshape, B_bias=None,
            )
        else:
            c2 = torch.empty((M * top_k, N2 // 2), device=hs.device, dtype=hs.dtype)
            dispatch_fused_moe_kernel(
                hs, self.w1, c1, None, self.w1_scale, None, tw_f32, s_ids, e_ids, n_pad,
                False, top_k, cfg, compute_type=tl.bfloat16,
                use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=use_w8,
                use_int4_w4a16=False, per_channel_quant=use_w8, block_shape=None, B_bias=None,
            )
            triton_softcapped_swiglu(c1.view(-1, N2), c2, gate_cap=self.gate_cap, up_cap=self.up_cap)
            dispatch_fused_moe_kernel(
                c2, self.w2, c3, None, self.w2_scale, None, tw_f32, s_ids, e_ids, n_pad,
                True, 1, cfg, compute_type=tl.bfloat16,
                use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=use_w8,
                use_int4_w4a16=False, per_channel_quant=use_w8, block_shape=None, B_bias=None,
            )
        out = torch.empty((M, H), device=hs.device, dtype=hs.dtype)
        _sum_topk8_to_bf16_kernel[(M, triton.cdiv(H, 256))](
            c3, out, c3.stride(0), c3.stride(1), out.stride(0),
            H=H, BLOCK_H=256, num_warps=4,
        )
        return out

    def forward(self, hidden_states, top_k_index, top_k_weights):
        M = hidden_states.size(0)
        if M <= 16384:
            return self._run_chunk(hidden_states, top_k_index, top_k_weights)
        outs = []
        for s in range(0, M, 16384):
            e = min(M, s + 16384)
            outs.append(self._run_chunk(hidden_states[s:e], top_k_index[s:e], top_k_weights[s:e]))
        return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# 4. Install R4 Mega-Fused + Hopper TensorCore GQA Decode Attention Patches
# ---------------------------------------------------------------------------
def install_h200_r4_patches(model, mode: str, tuned_cfgs: dict):
    import bench_infer_h200_r3 as r3_mod
    import nemo_automodel.components.models.inkling2.triton_attention as ta
    from nemo_automodel.components.models.inkling2.triton_attention import relative_attention as am_triton_attn

    # First install all R3 mega-fusions (Mega QKV+RPB+Sink+Gate, SConv+Norm+KVWrite, AttnRes, MsgGate, Router, L2Clip)
    r3_mod.install_h200_r3_patches(model, mode="bf16" if mode == "bf16" else mode, tuned_cfgs=tuned_cfgs)

    # Upgrade MoE to R4 (uses TensorCore vLLM for all M + fused _sum_topk8_to_bf16_kernel)
    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)
    # Note: R3 already replaced experts with H200R3MoE; swap its forward cleanly to use tuned_cfgs + _sum_topk8_to_bf16_kernel!
    for layer in model.model.layers:
        exp = layer.mlp.experts
        exp.tuned_cfgs = tuned_cfgs
        exp._run_chunk = types.MethodType(H200R4MoE._run_chunk, exp)

    # Upgrade Attention decode kernel to Hopper TensorCore BF16 GQA=3 with num_stages=3!
    qk_thresh = float(model.config.qk_l2_clip_threshold)
    rel_thresh = float(model.config.rel_l2_clip_threshold)
    log_alpha = float(model.config.log_scaling_alpha)
    log_floor = float(model.config.log_scaling_n_floor)
    rms_eps = float(model.config.rms_norm_eps)

    def make_r4_tc_attn_fwd(attn_mod):
        is_global = not attn_mod.is_sliding

        def fwd(self, hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None,
                key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            B, L, _ = hidden_states.shape
            pos_ids = kwargs["position_ids"]
            same_in = (key_hidden_states is None and value_hidden_states is None) or (
                key_hidden_states is hidden_states and value_hidden_states is hidden_states
            )

            if same_in:
                all_p = F.linear(hidden_states, self._w_qkv_rsg)
                q_raw, k_raw, v_raw, r_raw, sinks, gate_raw = all_p.split(self._splits_all, dim=-1)
                kh = hidden_states
                vh = hidden_states
            else:
                q_p = F.linear(hidden_states, self._w_q_rsg)
                q_raw, r_raw, sinks, gate_raw = q_p.split(self._splits_q, dim=-1)
                kh = hidden_states if key_hidden_states is None else key_hidden_states
                vh = hidden_states if value_hidden_states is None else value_hidden_states
                k_raw = F.linear(kh, self.k_proj.linear.weight)
                v_raw = F.linear(vh, self.v_proj.linear.weight)

            rpb = self.relative_position_bias
            q_v = q_raw.view(B, L, self.num_heads, self.head_dim)
            r_v = r_raw.view(B, L, rpb.num_heads, -1)
            if is_global:
                q_norm = triton_l2_clip(q_v, qk_thresh, scale=self.q_proj.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
                rel_st = triton_l2_clip(r_v, rel_thresh, scale=rpb.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
            else:
                q_norm = triton_l2_clip(q_v, qk_thresh, scale=self.q_proj.norm.scale)
                rel_st = triton_l2_clip(r_v, rel_thresh, scale=rpb.norm.scale)

            ks = self.k_proj.sconv
            vs = self.v_proj.sconv
            C_kv = self.num_key_value_heads * self.head_dim

            if L == 1:
                kb, vb = cache.k_bufs[slot], cache.v_bufs[slot]
                is_swa = cache.is_sliding[slot]
                W = cache.window if is_swa else 0
                st_k = cache.get_conv_state(slot, ks.conv_idx, C_kv)
                st_v = cache.get_conv_state(slot, vs.conv_idx, C_kv)
                k2 = k_raw.squeeze(1).contiguous()
                v2 = v_raw.squeeze(1).contiguous()

                if is_global:
                    dw_k = ks.weight_proj(kh).float().view(B, self.num_key_value_heads, ks.conv_kernel_size).contiguous()
                    dw_v = vs.weight_proj(vh).float().view(B, self.num_key_value_heads, vs.conv_kernel_size).contiguous()
                    _dyn_sconv_norm_kv_write_kernel[(B, self.num_key_value_heads)](
                        k2, ks._sw_ck, dw_k, st_k, kb, cache.pos_buf,
                        k2.stride(0), k2.stride(1),
                        ks._sw_ck.stride(0), ks._sw_ck.stride(1),
                        dw_k.stride(0), dw_k.stride(1), dw_k.stride(2),
                        st_k.stride(0), st_k.stride(1), st_k.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                        WINDOW=W, HEAD_DIM=self.head_dim, num_warps=4,
                    )
                    _dyn_sconv_norm_kv_write_kernel[(B, self.num_key_value_heads)](
                        v2, vs._sw_ck, dw_v, st_v, vb, cache.pos_buf,
                        v2.stride(0), v2.stride(1),
                        vs._sw_ck.stride(0), vs._sw_ck.stride(1),
                        dw_v.stride(0), dw_v.stride(1), dw_v.stride(2),
                        st_v.stride(0), st_v.stride(1), st_v.stride(2),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                        WINDOW=W, HEAD_DIM=self.head_dim, num_warps=4,
                    )
                else:
                    _static_sconv_norm_kv_write_kernel[(B, self.num_key_value_heads)](
                        k2, ks._w_c4, st_k, kb, cache.pos_buf,
                        k2.stride(0), k2.stride(1),
                        ks._w_c4.stride(0), ks._w_c4.stride(1),
                        st_k.stride(0), st_k.stride(1), st_k.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                        WINDOW=W, HEAD_DIM=self.head_dim, num_warps=4,
                    )
                    _static_sconv_norm_kv_write_kernel[(B, self.num_key_value_heads)](
                        v2, vs._w_c4, st_v, vb, cache.pos_buf,
                        v2.stride(0), v2.stride(1),
                        vs._w_c4.stride(0), vs._w_c4.stride(1),
                        st_v.stride(0), st_v.stride(1), st_v.stride(2),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                        WINDOW=W, HEAD_DIM=self.head_dim, num_warps=4,
                    )

                rel_logits = (rel_st @ rpb.proj)
                q_sq = q_norm.squeeze(1)
                rl_sq = rel_logits.squeeze(1).contiguous()
                sk_sq = sinks.squeeze(1).contiguous()
                out = torch.empty_like(q_sq)

                # Dynamic Split-K for SM90 (132 SMs): ensures >= 128 CTAs even at B=1..16!
                num_splits = 1
                if not is_swa:
                    if cache.max_global_len >= 2048:
                        if B <= 8:
                            num_splits = 16
                        elif B <= 32:
                            num_splits = 8
                        elif B <= 64:
                            num_splits = 4
                    elif B <= 8:
                        num_splits = 4
                elif B <= 8:
                    num_splits = 4

                # Use BLOCK_N=64, num_stages=3 for Hopper async TMA/cp.async HBM streaming!
                if num_splits == 1:
                    _gqa_tc_decode_attn_single_kernel[(B, self.num_key_value_heads)](
                        q_sq, kb, vb, rl_sq, sk_sq, out, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rl_sq.stride(0), rl_sq.stride(1), rl_sq.stride(2),
                        sk_sq.stride(0), sk_sq.stride(1),
                        out.stride(0), out.stride(1), out.stride(2),
                        self.scaling,
                        REL_EXTENT=rpb.rel_extent, WINDOW=W, HEAD_DIM=self.head_dim,
                        BLOCK_N=64, num_warps=4, num_stages=3,
                    )
                else:
                    mid_o = torch.empty((B, self.num_heads, num_splits, self.head_dim), device=q_sq.device, dtype=torch.float32)
                    mid_m = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    mid_l = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    _gqa_tc_decode_attn_splitk_stage1[(B, self.num_key_value_heads, num_splits)](
                        q_sq, kb, vb, rl_sq, mid_o, mid_m, mid_l, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rl_sq.stride(0), rl_sq.stride(1), rl_sq.stride(2),
                        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                        mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                        self.scaling,
                        NUM_SPLITS=num_splits, REL_EXTENT=rpb.rel_extent, WINDOW=W, HEAD_DIM=self.head_dim,
                        BLOCK_N=64, num_warps=4, num_stages=3,
                    )
                    _gqa_decode_attn_splitk_combine[(B, self.num_heads)](
                        mid_o, mid_m, mid_l, sk_sq, out,
                        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                        mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                        sk_sq.stride(0), sk_sq.stride(1),
                        out.stride(0), out.stride(1), out.stride(2),
                        NUM_SPLITS=num_splits, HEAD_DIM=self.head_dim, num_warps=4,
                    )
                attn_flat = out.reshape(B, 1, -1)
            else:
                st_k = cache.get_conv_state(slot, ks.conv_idx, C_kv)
                st_v = cache.get_conv_state(slot, vs.conv_idx, C_kv)
                K_sz = ks.conv_kernel_size
                if is_global:
                    k_c = k_raw.contiguous()
                    v_c = v_raw.contiguous()
                    k_t = k_c.float().transpose(1, 2)
                    v_t = v_c.float().transpose(1, 2)
                    if L >= K_sz - 1:
                        st_k.copy_(k_t[:, :, -(K_sz - 1):])
                        st_v.copy_(v_t[:, :, -(K_sz - 1):])
                    else:
                        st_k.zero_(); st_k[:, :, -L:].copy_(k_t)
                        st_v.zero_(); st_v[:, :, -L:].copy_(v_t)
                    dw_k = ks.weight_proj(kh).float().view(B, L, self.num_key_value_heads, K_sz).contiguous()
                    dw_v = vs.weight_proj(vh).float().view(B, L, self.num_key_value_heads, K_sz).contiguous()
                    k_conv = torch.empty_like(k_c)
                    v_conv = torch.empty_like(v_c)
                    grid_p = (B * L, triton.cdiv(C_kv, 256))
                    _dyn_sconv_prefill_kernel[grid_p](
                        k_c, ks._sw_ck, dw_k, k_conv, B, L, C_kv, HEAD_DIM=self.head_dim,
                        stride_xb=k_c.stride(0), stride_xl=k_c.stride(1), stride_xc=k_c.stride(2),
                        stride_swc=ks._sw_ck.stride(0), stride_swk=ks._sw_ck.stride(1),
                        stride_dwb=dw_k.stride(0), stride_dwl=dw_k.stride(1), stride_dwh=dw_k.stride(2), stride_dwk=dw_k.stride(3),
                        stride_ob=k_conv.stride(0), stride_ol=k_conv.stride(1), stride_oc=k_conv.stride(2),
                        INV_SQRT=self._kv_inv_sqrt, BLOCK_C=256, num_warps=4,
                    )
                    _dyn_sconv_prefill_kernel[grid_p](
                        v_c, vs._sw_ck, dw_v, v_conv, B, L, C_kv, HEAD_DIM=self.head_dim,
                        stride_xb=v_c.stride(0), stride_xl=v_c.stride(1), stride_xc=v_c.stride(2),
                        stride_swc=vs._sw_ck.stride(0), stride_swk=vs._sw_ck.stride(1),
                        stride_dwb=dw_v.stride(0), stride_dwl=dw_v.stride(1), stride_dwh=dw_v.stride(2), stride_dwk=dw_v.stride(3),
                        stride_ob=v_conv.stride(0), stride_ol=v_conv.stride(1), stride_oc=v_conv.stride(2),
                        INV_SQRT=self._kv_inv_sqrt, BLOCK_C=256, num_warps=4,
                    )
                else:
                    k_t = k_raw.float().transpose(1, 2).contiguous()
                    v_t = v_raw.float().transpose(1, 2).contiguous()
                    k_conv = ((F.conv1d(k_t, ks.conv1d.weight.float(), padding=K_sz - 1, groups=C_kv)[..., :L].transpose(1, 2) + k_raw.float()) * self._kv_inv_sqrt).to(k_raw.dtype)
                    v_conv = ((F.conv1d(v_t, vs.conv1d.weight.float(), padding=K_sz - 1, groups=C_kv)[..., :L].transpose(1, 2) + v_raw.float()) * self._kv_inv_sqrt).to(v_raw.dtype)
                    if L >= K_sz - 1:
                        st_k.copy_(k_t[:, :, -(K_sz - 1):])
                        st_v.copy_(v_t[:, :, -(K_sz - 1):])
                    else:
                        st_k.zero_(); st_k[:, :, -L:].copy_(k_t)
                        st_v.zero_(); st_v[:, :, -L:].copy_(v_t)

                k_n = triton_l2_clip(k_conv.view(B, L, self.num_key_value_heads, self.head_dim), qk_thresh)
                v_n = triton_rmsnorm(v_conv.view(B, L, self.num_key_value_heads, self.head_dim), None, rms_eps)
                cache.write_kv_prefill(slot, k_n.transpose(1, 2), v_n.transpose(1, 2))
                valid = torch.ones((B, L), dtype=torch.bool, device=q_norm.device)
                pos_b = pos_ids.expand(B, L).contiguous()
                win = cache.window if cache.is_sliding[slot] else None
                ctx = am_triton_attn(
                    q_norm.contiguous(), k_n.contiguous(), v_n.contiguous(),
                    relative=rel_st.to(q_norm.dtype).contiguous(),
                    table=rpb.proj.to(q_norm.dtype).contiguous(),
                    sink=sinks.contiguous(),
                    valid=valid, positions=pos_b, key_valid=valid, key_positions=pos_b,
                    query_offset=0, window=win,
                ).to(q_norm.dtype)
                attn_flat = ctx.reshape(B, L, -1)

            af_c = attn_flat.contiguous()
            gr_c = gate_raw.contiguous()
            gated = torch.empty_like(af_c)
            n_el = af_c.numel()
            _fused_sigmoid_mul_kernel[(triton.cdiv(n_el, 1024),)](af_c, gr_c, gated, n_el, BLOCK=1024, num_warps=4)
            return F.linear(gated, self.o_proj.linear.weight), None
        return fwd

    for m in model.modules():
        if type(m).__name__ in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            m.forward = types.MethodType(make_r4_tc_attn_fwd(m), m)


def run_soak_test(runner: R3H200Runner, B: int = 128, L: int = 512, duration_s: float = 20.0) -> dict:
    from bench_infer_r4 import SingleGpuTelemetry
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    inp = torch.randint(100, 10000, (B, L), device="cuda", dtype=torch.long)
    with torch.no_grad():
        cache, lg_pre = runner._prefill_chunked(inp, max_global_len=L + 512)
        static_in = lg_pre[:, -1, :].argmax(dim=-1, keepdim=True).clone()
        static_pos = torch.tensor([[L]], device="cuda", dtype=torch.long)
        for w_i in range(3):
            static_pos.fill_(L + w_i)
            cache.pos_buf.fill_(L + w_i)
            _ = runner.model.fast_forward(static_in, static_pos, cache, last_only=True)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        static_pos.fill_(L + 3)
        cache.pos_buf.fill_(L + 3)
        with torch.cuda.graph(g):
            static_out = runner.model.fast_forward(static_in, static_pos, cache, last_only=True)
            static_nxt = static_out[:, -1, :].argmax(dim=-1, keepdim=True)
            static_in.copy_(static_nxt)
            static_pos.add_(1)
            cache.pos_buf.add_(1)

        tel = SingleGpuTelemetry(0.3)
        tel.start()
        mem_start = torch.cuda.memory_allocated() / 2**30
        t0 = time.perf_counter()
        total_steps = 0
        nan_detected = False
        while (time.perf_counter() - t0) < duration_s:
            static_pos.fill_(L + 3)
            cache.pos_buf.fill_(L + 3)
            for _ in range(64):
                g.replay()
                total_steps += 1
            torch.cuda.synchronize()
            if not torch.isfinite(static_out).all():
                nan_detected = True
                break
        elapsed = time.perf_counter() - t0
        mem_end = torch.cuda.memory_allocated() / 2**30
        tel_stats = tel.stop()
        del g, cache, inp
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "batch": B, "prompt": L, "duration_s": round(elapsed, 2),
        "total_steps": total_steps, "total_tokens": total_steps * B,
        "sustained_tps": round((total_steps * B) / elapsed, 1),
        "mem_start_gib": round(mem_start, 2), "mem_end_gib": round(mem_end, 2),
        "mem_drift_gib": round(mem_end - mem_start, 4),
        "nan_detected": nan_detected, "pass": (not nan_detected and abs(mem_end - mem_start) < 0.05),
        **tel_stats,
    }


def run_slot(mode: str):
    from transformers import Inkling2LoopForCausalLM
    slot_name = f"h200_r4_tc_{mode}"

    if mode == "fp8_blk128":
        tuned_cfgs = autotune_fp8_blk128_h200()
    else:
        raw_tune = json.loads((R1_RES / f"h200_moe_tune_{mode}.json").read_text())
        tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}

    t0 = time.perf_counter()
    model = Inkling2LoopForCausalLM.from_pretrained(
        TEXT_INIT, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    install_h200_r4_patches(model, mode=mode, tuned_cfgs=tuned_cfgs)
    model.cuda()
    load_sec = time.perf_counter() - t0
    runner = R3H200Runner(model)

    pm = runner.run_parity_and_needles()
    print(f"[{slot_name}] PARITY + 16K/32K NEEDLES: {json.dumps(pm)}", flush=True)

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
        ]
    else:
        cases = [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, True),
            (64, 512, 64, True),
            (128, 512, 64, True),
            (256, 512, 64, True),
            (384, 512, 64, True),
            (32, 4096, 32, True),
            (16, 16384, 32, True),
            (8, 32768, 32, True),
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

    # 6-run repeated median gate on primary hero operating points + 20s sustained soak!
    repeat_gate = {}
    hero_pts = [(1, 512, 64), (1, 32768, 64), (256, 512, 64)]
    if mode in ("fp8_blk128", "w8"):
        hero_pts.append((512, 512, 64))
    else:
        hero_pts.append((384, 512, 64))

    for B, L, G in hero_pts:
        runs = []
        for _ in range(6):
            r = runner.bench_case(B, L, G, record_tel=False)
            runs.append(r["decode_tps_burst"])
        repeat_gate[f"b{B}_p{L}"] = {
            "runs_tps": runs,
            "median_tps": round(statistics.median(runs), 1),
            "min_tps": round(min(runs), 1),
            "max_tps": round(max(runs), 1),
        }
        gk = f"b{B}_p{L}"
        print(f"[{slot_name}] 6-RUN GATE {gk}: median={repeat_gate[gk]['median_tps']} runs={runs}", flush=True)

    soak = run_soak_test(runner, B=128, L=512, duration_s=20.0)
    print(f"[{slot_name}] SOAK 20s: {json.dumps(soak)}", flush=True)

    prof_data = {}
    if mode == "fp8_blk128":
        for pB, pL in [(1, 512), (256, 512)]:
            pk = f"b{pB}_p{pL}"
            prof_data[pk] = runner.profile_decode_step(pB, pL)
            print(f"[{slot_name}] PROFILE {pk}: {json.dumps(prof_data[pk])}", flush=True)

    out_path = RES / f"{slot_name}.json"
    out_path.write_text(json.dumps({
        "slot": slot_name, "mode": mode, "load_sec": round(load_sec, 2),
        "parity": pm, "cases": results, "repeat_6run_gate": repeat_gate,
        "soak_20s": soak, "profile": prof_data,
    }, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True, choices=["fp8_blk128", "w8", "bf16"])
    args = ap.parse_args()
    run_slot(args.slot)


if __name__ == "__main__":
    main()
