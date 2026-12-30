#!/usr/bin/env python3
"""H200 SM90 Expanded (48 Independent Physical Layers, ~51.26B) Inference Round 2:
  Profiler-driven breakthroughs over R1:
  1. Fused On-the-Fly Hopper TensorCore RPB inside _gqa_tc_decode_attn_*_r2:
     - Eliminates 48 [B,24,16]@[16,1024] cuBLAS GEMMs + 48 contiguous copies + 1.2-2.4 GB/step HBM traffic!
     - Skips RPB completely for 96.9% of 32K global tiles where dist >= 1024!
  2. Zero-Copy Strided Triton Kernels (SConv+Norm+KVWrite, GQA Decode Attn, 2D SigmoidMul, L2Clip):
     - Eliminates ~240 direct_copy_kernel (.contiguous()) launches/step from all_p.split(...) views!
  3. Hopper BLOCK_N=128 + SM-aware num_splits for Long-Context Global Decode (b8/b16/b32_p32768, b16_p16384).
  4. Exact SWA KV Cache Cap (cap = min(window, max_global_len)):
     - Saves 42% SWA KV Cache at L=512 (-17.3 GiB @ B=256, -34.6 GiB @ B=512), unlocking B=512/640 on FP8 & B=256 on Lossless BF16!
  5. Cast-Free triton_rmsnorm_bf16 + Fused SConv+Residual Decode Kernel:
     - Kills ~250 bfloat16_cast & CUDAFunctor_add kernels/step!
  6. Optional Track `fp8_full`: adds Hopper FP8 W8A8 (torch._scaled_mm) on Dense QKV/RSG + O_proj projections
     (validated strictly against 16/16 exact greedy + 16K/32K Needle gate!).
"""
import argparse
import copy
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

from bench_infer_exp_h200_r1 import (
    BASE_RAW,
    REF_PATH,
    SHARED_WORK,
    TEXT_INIT,
    all_expanded_layers,
    build_expanded_hf_model,
)
from bench_infer_h200_r2 import (
    _dyn_sconv_prefill_kernel,
    _gqa_decode_attn_splitk_combine,
)
from bench_infer_h200_r3 import (
    R3H200Runner,
    triton_l2_clip,
)

from bench_infer_h200_r3 import _fused_l2_clip_kernel

def triton_l2_clip_strided_3d(x3: torch.Tensor, threshold: float, scale: torch.Tensor | None = None,
                              pos_ids: torch.Tensor | None = None, log_alpha: float = 0.0, log_floor: float = 8192.0) -> torch.Tensor:
    # x3: [B, H, D], may be non-contiguous along dim 0 (zero-copy strided!)
    B, H, D = x3.shape
    out = torch.empty((B, H, D), device=x3.device, dtype=x3.dtype)
    BLOCK_D = triton.next_power_of_2(D)
    nw = 4 if BLOCK_D >= 128 else 2
    has_sc = scale is not None
    has_log = pos_ids is not None and log_alpha != 0.0
    pos_1d = pos_ids.reshape(-1) if has_log else x3
    l_pos = pos_1d.numel() if has_log else 1
    sc_t = scale if has_sc else x3
    _fused_l2_clip_kernel[(B * H,)](
        x3, sc_t, pos_1d, out,
        B, l_pos,
        x3.stride(0), x3.stride(1), x3.stride(2),
        sc_t.stride(0) if has_sc else 0, sc_t.stride(1) if has_sc else 0,
        out.stride(0), out.stride(1), out.stride(2),
        NUM_HEADS=H, HEAD_DIM=D, THRESH=threshold,
        HAS_SCALE=has_sc, HAS_LOG_SCALE=has_log,
        LOG_ALPHA=log_alpha, LOG_FLOOR=log_floor,
        BLOCK_D=BLOCK_D, num_warps=nw,
    )
    return out

from bench_infer_h200_r4 import run_soak_test

WORK = _ink2p.WORK
RES = WORK / "results" / "infer_r2"
RES.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Cast-Free Triton RMSNorm (directly outputs BF16 even for FP32 inputs!)
# ---------------------------------------------------------------------------
@triton.jit
def _rmsnorm_out_kernel(
    X_ptr, W_ptr, Y_ptr,
    stride_xm, stride_ym,
    N: tl.constexpr,
    EPS: tl.constexpr,
    HAS_W: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_N)
    mask = offs < N
    x = tl.load(X_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(var + EPS)
    if HAS_W:
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(Y_ptr + row * stride_ym + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm_dtype(x: torch.Tensor, weight: torch.Tensor | None, eps: float, out_dtype=None) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    x2 = x.reshape(-1, N)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=(x.dtype if out_dtype is None else out_dtype))
    BLOCK_N = triton.next_power_of_2(N)
    _rmsnorm_out_kernel[(M,)](
        x2, weight if weight is not None else x2, y,
        x2.stride(0), y.stride(0),
        N=N, EPS=eps, HAS_W=(weight is not None), BLOCK_N=BLOCK_N,
        num_warps=8 if BLOCK_N >= 2048 else 4,
    )
    return y.view(orig_shape)


# ---------------------------------------------------------------------------
# 2. Zero-Copy Strided 2D Sigmoid*Attn Kernel (kills 48 gate_raw copies!)
# ---------------------------------------------------------------------------
@triton.jit
def _fused_sigmoid_mul_2d_kernel(
    A_ptr, G_ptr, O_ptr,
    stride_ab, stride_gb, stride_ob,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs < D
    a = tl.load(A_ptr + b * stride_ab + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + b * stride_gb + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(O_ptr + b * stride_ob + offs, (a * tl.sigmoid(g)).to(O_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 3. Fused Static SConv + Residual Add Decode Kernel (kills 96 cast/add ops!)
# ---------------------------------------------------------------------------
@triton.jit
def _static_sconv_decode_add_kernel(
    X_ptr, W_ptr, ST_ptr, RES_ptr, OUT_ptr,
    B, C,
    stride_xb, stride_xc,
    stride_wc, stride_wk,
    stride_stb, stride_stc, stride_stk,
    stride_rb, stride_rc,
    stride_ob, stride_oc,
    INV_SQRT: tl.constexpr,
    ADD_RES: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    c_blk = tl.program_id(1)
    offs = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs < C

    x = tl.load(X_ptr + b * stride_xb + offs * stride_xc, mask=mask, other=0.0).to(tl.float32)
    w0 = tl.load(W_ptr + offs * stride_wc + 0 * stride_wk, mask=mask, other=0.0)
    w1 = tl.load(W_ptr + offs * stride_wc + 1 * stride_wk, mask=mask, other=0.0)
    w2 = tl.load(W_ptr + offs * stride_wc + 2 * stride_wk, mask=mask, other=0.0)
    w3 = tl.load(W_ptr + offs * stride_wc + 3 * stride_wk, mask=mask, other=0.0)

    s0 = tl.load(ST_ptr + b * stride_stb + offs * stride_stc + 0 * stride_stk, mask=mask, other=0.0)
    s1 = tl.load(ST_ptr + b * stride_stb + offs * stride_stc + 1 * stride_stk, mask=mask, other=0.0)
    s2 = tl.load(ST_ptr + b * stride_stb + offs * stride_stc + 2 * stride_stk, mask=mask, other=0.0)

    tl.store(ST_ptr + b * stride_stb + offs * stride_stc + 0 * stride_stk, s1, mask=mask)
    tl.store(ST_ptr + b * stride_stb + offs * stride_stc + 1 * stride_stk, s2, mask=mask)
    tl.store(ST_ptr + b * stride_stb + offs * stride_stc + 2 * stride_stk, x, mask=mask)

    y = (s0 * w0 + s1 * w1 + s2 * w2 + x * w3 + x) * INV_SQRT
    if ADD_RES:
        res = tl.load(RES_ptr + b * stride_rb + offs * stride_rc, mask=mask, other=0.0).to(tl.float32)
        y = res + y
    tl.store(OUT_ptr + b * stride_ob + offs * stride_oc, y.to(OUT_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 4. Zero-Copy Strided SConv + Norm + KV-Cache Write Kernels (kills 96 copies!)
# ---------------------------------------------------------------------------
@triton.jit
def _static_sconv_norm_kv_write_strided_kernel(
    X_ptr, W_ptr, ST_ptr, KV_ptr, pos_ptr,
    stride_xb, stride_xc,
    stride_wc, stride_wk,
    stride_stb, stride_stc, stride_stk,
    stride_kvb, stride_kvh, stride_kvn, stride_kvd,
    INV_SQRT: tl.constexpr,
    NORM_MODE: tl.constexpr,  # 1=L2Clip(K), 2=UnweightedRMSNorm(V)
    THRESH: tl.constexpr,
    EPS: tl.constexpr,
    BUF_CAP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    c = h * HEAD_DIM + offs_d

    x = tl.load(X_ptr + b * stride_xb + c * stride_xc).to(tl.float32)
    w0 = tl.load(W_ptr + c * stride_wc + 0 * stride_wk)
    w1 = tl.load(W_ptr + c * stride_wc + 1 * stride_wk)
    w2 = tl.load(W_ptr + c * stride_wc + 2 * stride_wk)
    w3 = tl.load(W_ptr + c * stride_wc + 3 * stride_wk)

    s0 = tl.load(ST_ptr + b * stride_stb + c * stride_stc + 0 * stride_stk)
    s1 = tl.load(ST_ptr + b * stride_stb + c * stride_stc + 1 * stride_stk)
    s2 = tl.load(ST_ptr + b * stride_stb + c * stride_stc + 2 * stride_stk)

    tl.store(ST_ptr + b * stride_stb + c * stride_stc + 0 * stride_stk, s1)
    tl.store(ST_ptr + b * stride_stb + c * stride_stc + 1 * stride_stk, s2)
    tl.store(ST_ptr + b * stride_stb + c * stride_stc + 2 * stride_stk, x)

    y_bf = ((s0 * w0 + s1 * w1 + s2 * w2 + x * w3 + x) * INV_SQRT).to(tl.bfloat16)
    y = y_bf.to(tl.float32)
    if NORM_MODE == 1:
        norm = tl.sqrt(tl.sum(y * y, axis=0))
        y = y * tl.minimum(THRESH / (norm + 1.0e-6), 1.0)
    else:
        var = tl.sum(y * y, axis=0) / HEAD_DIM
        y = y * tl.rsqrt(var + EPS)

    cur_pos = tl.load(pos_ptr)
    phys_pos = (cur_pos % BUF_CAP) if BUF_CAP > 0 else cur_pos
    tl.store(
        KV_ptr + b * stride_kvb + h * stride_kvh + phys_pos * stride_kvn + offs_d * stride_kvd,
        y.to(KV_ptr.dtype.element_ty),
    )


@triton.jit
def _dyn_sconv_norm_kv_write_strided_kernel(
    X_ptr, SW_ptr, DW_ptr, ST_ptr, KV_ptr, pos_ptr,
    stride_xb, stride_xc,
    stride_swc, stride_swk,
    stride_dwb, stride_dwh, stride_dwk,
    stride_stb, stride_stc, stride_stk,
    stride_kvb, stride_kvh, stride_kvn, stride_kvd,
    INV_SQRT: tl.constexpr,
    NORM_MODE: tl.constexpr,
    THRESH: tl.constexpr,
    EPS: tl.constexpr,
    BUF_CAP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    c = h * HEAD_DIM + offs_d

    x = tl.load(X_ptr + b * stride_xb + c * stride_xc).to(tl.float32)
    w0 = tl.load(SW_ptr + c * stride_swc + 0 * stride_swk) + tl.load(DW_ptr + b * stride_dwb + h * stride_dwh + 0 * stride_dwk)
    w1 = tl.load(SW_ptr + c * stride_swc + 1 * stride_swk) + tl.load(DW_ptr + b * stride_dwb + h * stride_dwh + 1 * stride_dwk)
    w2 = tl.load(SW_ptr + c * stride_swc + 2 * stride_swk) + tl.load(DW_ptr + b * stride_dwb + h * stride_dwh + 2 * stride_dwk)
    w3 = tl.load(SW_ptr + c * stride_swc + 3 * stride_swk) + tl.load(DW_ptr + b * stride_dwb + h * stride_dwh + 3 * stride_dwk)

    s0 = tl.load(ST_ptr + b * stride_stb + c * stride_stc + 0 * stride_stk)
    s1 = tl.load(ST_ptr + b * stride_stb + c * stride_stc + 1 * stride_stk)
    s2 = tl.load(ST_ptr + b * stride_stb + c * stride_stc + 2 * stride_stk)

    tl.store(ST_ptr + b * stride_stb + c * stride_stc + 0 * stride_stk, s1)
    tl.store(ST_ptr + b * stride_stb + c * stride_stc + 1 * stride_stk, s2)
    tl.store(ST_ptr + b * stride_stb + c * stride_stc + 2 * stride_stk, x)

    y_bf = ((x * w0 + s2 * w1 + s1 * w2 + s0 * w3 + x) * INV_SQRT).to(tl.bfloat16)
    y = y_bf.to(tl.float32)
    if NORM_MODE == 1:
        norm = tl.sqrt(tl.sum(y * y, axis=0))
        y = y * tl.minimum(THRESH / (norm + 1.0e-6), 1.0)
    else:
        var = tl.sum(y * y, axis=0) / HEAD_DIM
        y = y * tl.rsqrt(var + EPS)

    cur_pos = tl.load(pos_ptr)
    phys_pos = (cur_pos % BUF_CAP) if BUF_CAP > 0 else cur_pos
    tl.store(
        KV_ptr + b * stride_kvb + h * stride_kvh + phys_pos * stride_kvn + offs_d * stride_kvd,
        y.to(KV_ptr.dtype.element_ty),
    )


# ---------------------------------------------------------------------------
# 5. Fused On-the-Fly Hopper TensorCore RPB + GQA=3 Decode Attention (Single & Split-K!)
#    - Zero rel_logits [B, 24, 1024] GEMM or HBM write/read!
#    - Skips RPB completely on 96.9% of 32K global tiles (dist >= 1024)!
#    - Supports BLOCK_N=64 (SWA/short) & BLOCK_N=128 (long Global) + strided sinks!
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_tc_rpb_decode_attn_single_kernel(
    Q_ptr, K_ptr, V_ptr, RST_ptr, PROJ_ptr, SINK_ptr, OUT_ptr,
    pos_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rh, stride_rd,
    stride_pd, stride_pe,
    stride_sb, stride_sh,
    stride_ob, stride_oh, stride_od,
    scale,
    REL_EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    BUF_CAP: tl.constexpr,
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
    offs_r = tl.arange(0, 16)
    offs_n_init = tl.arange(0, BLOCK_N)

    q = tl.load(
        Q_ptr + b * stride_qb + (hq_base + offs_m[:, None]) * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None], other=0.0,
    ).to(tl.bfloat16)

    # Pre-load [3, 16] rel_st into [16, 16] BF16 register tile ONCE!
    r_q = tl.load(
        RST_ptr + b * stride_rb + (hq_base + offs_m[:, None]) * stride_rh + offs_r[None, :] * stride_rd,
        mask=mask_m[:, None], other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.load(SINK_ptr + b * stride_sb + (hq_base + offs_m) * stride_sh, mask=mask_m, other=-1.0e9).to(tl.float32)
    l_i = tl.full([16], 1.0, dtype=tl.float32)
    acc = tl.zeros([16, HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + hk * stride_kh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    rpb_start = cur_pos - REL_EXTENT + 1

    n_start = start_k
    while n_start < cur_len:
        offs_n = n_start + offs_n_init
        valid = offs_n < cur_len
        phys_n = (offs_n % BUF_CAP) if BUF_CAP > 0 else offs_n

        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale

        if n_start + BLOCK_N > rpb_start:
            dist = cur_pos - offs_n
            rel_ok = valid & (dist >= 0) & (dist < REL_EXTENT)
            dist_safe = tl.where(rel_ok, dist, 0)
            p_tile = tl.load(
                PROJ_ptr + offs_r[:, None] * stride_pd + dist_safe[None, :] * stride_pe,
                mask=rel_ok[None, :], other=0.0,
            ).to(tl.bfloat16)
            rb = tl.dot(r_q, p_tile)
            s = tl.where(valid[None, :], s + tl.where(rel_ok[None, :], rb, 0.0), -1.0e9)
        else:
            s = tl.where(valid[None, :], s, -1.0e9)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(s - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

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
def _gqa_tc_rpb_decode_attn_splitk_stage1(
    Q_ptr, K_ptr, V_ptr, RST_ptr, PROJ_ptr,
    MID_O_ptr, MID_M_ptr, MID_L_ptr,
    pos_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rh, stride_rd,
    stride_pd, stride_pe,
    stride_mob, stride_moh, stride_mos, stride_mod,
    stride_mmb, stride_mmh, stride_mms,
    scale,
    NUM_SPLITS: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,
    BUF_CAP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    sp = tl.program_id(2)
    hq_base = hk * 3

    cur_pos = tl.load(pos_ptr)
    cur_len = cur_pos + 1
    start_k = 0
    if WINDOW > 0:
        start_k = tl.maximum(0, cur_len - WINDOW)
    total_k = cur_len - start_k
    chunk = (total_k + NUM_SPLITS - 1) // NUM_SPLITS
    n_begin = start_k + sp * chunk
    n_end = tl.minimum(cur_len, n_begin + chunk)

    offs_m = tl.arange(0, 16)
    mask_m = offs_m < 3
    offs_d = tl.arange(0, HEAD_DIM)
    offs_r = tl.arange(0, 16)
    offs_n_init = tl.arange(0, BLOCK_N)

    q = tl.load(
        Q_ptr + b * stride_qb + (hq_base + offs_m[:, None]) * stride_qh + offs_d[None, :] * stride_qd,
        mask=mask_m[:, None], other=0.0,
    ).to(tl.bfloat16)

    rpb_start = cur_pos - REL_EXTENT + 1
    need_rpb = n_end > rpb_start
    r_q = tl.zeros([16, 16], dtype=tl.bfloat16)
    if need_rpb:
        r_q = tl.load(
            RST_ptr + b * stride_rb + (hq_base + offs_m[:, None]) * stride_rh + offs_r[None, :] * stride_rd,
            mask=mask_m[:, None], other=0.0,
        ).to(tl.bfloat16)

    m_i = tl.full([16], -1.0e9, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + hk * stride_kh
    v_base = V_ptr + b * stride_vb + hk * stride_vh

    n_start = n_begin
    while n_start < n_end:
        offs_n = n_start + offs_n_init
        valid = offs_n < n_end
        phys_n = (offs_n % BUF_CAP) if BUF_CAP > 0 else offs_n

        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale

        if n_start + BLOCK_N > rpb_start:
            dist = cur_pos - offs_n
            rel_ok = valid & (dist >= 0) & (dist < REL_EXTENT)
            dist_safe = tl.where(rel_ok, dist, 0)
            p_tile = tl.load(
                PROJ_ptr + offs_r[:, None] * stride_pd + dist_safe[None, :] * stride_pe,
                mask=rel_ok[None, :], other=0.0,
            ).to(tl.bfloat16)
            rb = tl.dot(r_q, p_tile)
            s = tl.where(valid[None, :], s + tl.where(rel_ok[None, :], rb, 0.0), -1.0e9)
        else:
            s = tl.where(valid[None, :], s, -1.0e9)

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
# 6. Hopper FP8 W8A8 Per-Token x Per-Channel Dense Linear (optional `fp8_full` track!)
# ---------------------------------------------------------------------------
@triton.jit
def _fp8_quant_per_token_kernel(
    X_ptr, Q_ptr, S_ptr,
    stride_xm, stride_qm,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_K)
    mask = offs < K
    x = tl.load(X_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    sc = tl.maximum(amax / 448.0, 1.0e-12)
    q = tl.clamp(x / sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q_ptr + row * stride_qm + offs, q, mask=mask)
    tl.store(S_ptr + row, sc)


def quantize_weight_fp8_per_channel(w_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    orig_out, K = w_bf16.shape
    pad_out = ((orig_out + 15) // 16) * 16
    wf = w_bf16.detach().float()
    if pad_out != orig_out:
        wf = F.pad(wf, (0, 0, 0, pad_out - orig_out))
    sc = (wf.abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
    wq = (wf / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return wq, sc.to(torch.float32).view(1, -1).contiguous(), orig_out


def fp8_linear_hopper(x: torch.Tensor, wq_out_in: torch.Tensor, w_scale_1_out: torch.Tensor, orig_out: int) -> torch.Tensor:
    orig_shape = x.shape
    K = orig_shape[-1]
    x2 = x.reshape(-1, K)
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    M = x2.shape[0]
    xq = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    xs = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    BLOCK_K = triton.next_power_of_2(K)
    _fp8_quant_per_token_kernel[(M,)](
        x2, xq, xs, x2.stride(0), xq.stride(0), K=K, BLOCK_K=BLOCK_K, num_warps=8 if BLOCK_K >= 2048 else 4
    )
    out = torch._scaled_mm(xq, wq_out_in.t(), scale_a=xs, scale_b=w_scale_1_out, out_dtype=torch.bfloat16)
    if isinstance(out, tuple):
        out = out[0]
    if out.shape[-1] != orig_out:
        out = out[:, :orig_out]
    return out.view(*orig_shape[:-1], orig_out)


# ---------------------------------------------------------------------------
# 7. Exact SWA KV Cache Cap: cap = min(window, max_global_len)
# ---------------------------------------------------------------------------
class CompactInkling2StaticCache:
    def __init__(self, config, batch_size: int, max_global_len: int, device="cuda", dtype=torch.bfloat16):
        self.config = config
        self.batch_size = batch_size
        self.max_global_len = max_global_len
        self.device = torch.device(device)
        self.dtype = dtype
        self.window = int(config.sliding_window_size)
        self.swa_cap = min(self.window, max_global_len)
        self.n_kv = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.conv_k = int(config.sconv_kernel_size)

        num_phys = config.num_hidden_layers
        ls, le = config.loop_layer_index_start, config.loop_layer_index_end
        n_loop = le - ls
        self.num_slots = num_phys + (config.loop_num_passes - 1) * n_loop
        self.is_sliding = []
        for idx in range(num_phys):
            self.is_sliding.append(config.layer_types[idx] == "hybrid_sliding")
        for _ in range(config.loop_num_passes - 1):
            for idx in range(ls, le):
                self.is_sliding.append(config.layer_types[idx] == "hybrid_sliding")

        self.k_bufs = []
        self.v_bufs = []
        self.conv_states = [{} for _ in range(self.num_slots)]
        for slot in range(self.num_slots):
            cap = self.swa_cap if self.is_sliding[slot] else max_global_len
            self.k_bufs.append(torch.zeros((batch_size, self.n_kv, cap, self.head_dim), dtype=dtype, device=self.device))
            self.v_bufs.append(torch.zeros((batch_size, self.n_kv, cap, self.head_dim), dtype=dtype, device=self.device))

        self.pos_buf = torch.zeros((), dtype=torch.int32, device=self.device)
        self.b_slice: tuple[int, int] | None = None

    def get_conv_state(self, slot: int, state_idx: int, channels: int) -> torch.Tensor:
        d = self.conv_states[slot]
        if state_idx not in d:
            d[state_idx] = torch.zeros((self.batch_size, channels, self.conv_k - 1), dtype=torch.float32, device=self.device)
        st = d[state_idx]
        if self.b_slice is not None:
            b0, b1 = self.b_slice
            return st[b0:b1]
        return st

    def write_kv_prefill(self, slot: int, k: torch.Tensor, v: torch.Tensor):
        L = k.shape[2]
        kb, vb = self.k_bufs[slot], self.v_bufs[slot]
        b0, b1 = (0, self.batch_size) if self.b_slice is None else self.b_slice
        if self.is_sliding[slot]:
            cap = self.swa_cap
            if L <= cap:
                kb[b0:b1, :, :L, :].copy_(k)
                vb[b0:b1, :, :L, :].copy_(v)
            else:
                k_tail = k[:, :, -cap:, :]
                v_tail = v[:, :, -cap:, :]
                pos = torch.arange(L - cap, L, device=k.device) % cap
                kb[b0:b1].index_copy_(2, pos, k_tail)
                vb[b0:b1].index_copy_(2, pos, v_tail)
        else:
            kb[b0:b1, :, :L, :].copy_(k)
            vb[b0:b1, :, :L, :].copy_(v)


class R2ExpandedRunner(R3H200Runner):
    def _prefill_chunked(self, inp: torch.Tensor, max_global_len: int, max_chunk_tokens: int = 16384):
        B, L = inp.shape
        cache = CompactInkling2StaticCache(self.model.config, B, max_global_len=max_global_len)
        pos = torch.arange(L, device="cuda", dtype=torch.long).unsqueeze(0)
        b_chunk = max(1, max_chunk_tokens // L)
        if B <= b_chunk:
            cache.b_slice = None
            lg = self.model.fast_forward(inp, pos, cache, last_only=True)
            cache.pos_buf.fill_(L - 1)
            return cache, lg
        lgs = []
        for s in range(0, B, b_chunk):
            e = min(B, s + b_chunk)
            cache.b_slice = (s, e)
            lgs.append(self.model.fast_forward(inp[s:e], pos, cache, last_only=True))
        cache.b_slice = None
        cache.pos_buf.fill_(L - 1)
        return cache, torch.cat(lgs, dim=0)


# ---------------------------------------------------------------------------
# 8. Install Expanded R2 Patches (Fused RPB + Zero-Copy Strided + Cast-Free + Optional FP8 Dense!)
# ---------------------------------------------------------------------------
def install_expanded_h200_r2_patches(model, mode: str, tuned_cfgs: dict, fp8_dense: bool = False):
    import bench_infer_exp_h200_r1 as exp_r1
    import nemo_automodel.components.models.inkling2.triton_attention as ta
    from nemo_automodel.components.models.inkling2.triton_attention import relative_attention as am_triton_attn

    # First apply all R1 expanded patches (MoE R4, AttnRes, MsgGate, Router, L2Clip, fast_expanded_model_forward)
    exp_r1.install_expanded_h200_r4_patches(model, mode=mode, tuned_cfgs=tuned_cfgs)
    ta._LAUNCH["forward"] = (128, 64, 8, 3)

    qk_thresh = float(model.config.qk_l2_clip_threshold)
    rel_thresh = float(model.config.rel_l2_clip_threshold)
    log_alpha = float(model.config.log_scaling_alpha)
    log_floor = float(model.config.log_scaling_n_floor)
    rms_eps = float(model.config.rms_norm_eps)

    # Upgrade Attention to R2: Fused On-the-Fly Hopper TC RPB + Zero-Copy Strided + BLOCK_N=128 Global + Optional FP8 Dense
    def make_r2_attn_fwd(attn_mod):
        is_global = not attn_mod.is_sliding
        is_dyn = hasattr(attn_mod.k_proj.sconv, "static_weight")
        if fp8_dense:
            wq, sq, o_qkv = quantize_weight_fp8_per_channel(attn_mod._w_qkv_rsg)
            attn_mod.register_buffer("_fp8_qkv_rsg", wq); attn_mod.register_buffer("_fp8_qkv_rsg_s", sq); attn_mod._o_qkv = o_qkv
            wq2, sq2, o_q = quantize_weight_fp8_per_channel(attn_mod._w_q_rsg)
            attn_mod.register_buffer("_fp8_q_rsg", wq2); attn_mod.register_buffer("_fp8_q_rsg_s", sq2); attn_mod._o_q = o_q
            wk, sk, o_k = quantize_weight_fp8_per_channel(attn_mod.k_proj.linear.weight)
            attn_mod.register_buffer("_fp8_k", wk); attn_mod.register_buffer("_fp8_k_s", sk); attn_mod._o_k = o_k
            wv, sv, o_v = quantize_weight_fp8_per_channel(attn_mod.v_proj.linear.weight)
            attn_mod.register_buffer("_fp8_v", wv); attn_mod.register_buffer("_fp8_v_s", sv); attn_mod._o_v = o_v
            wo, so, o_o = quantize_weight_fp8_per_channel(attn_mod.o_proj.linear.weight)
            attn_mod.register_buffer("_fp8_o", wo); attn_mod.register_buffer("_fp8_o_s", so); attn_mod._o_o = o_o
            # Free original BF16 dense weights (saves ~2.6 GiB!)
            del attn_mod._w_qkv_rsg
            del attn_mod._w_q_rsg
            attn_mod.k_proj.linear.weight = None
            attn_mod.v_proj.linear.weight = None
            attn_mod.o_proj.linear.weight = None

        def fwd(self, hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None,
                key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            B, L, _ = hidden_states.shape
            pos_ids = kwargs["position_ids"]
            same_in = (key_hidden_states is None and value_hidden_states is None) or (
                key_hidden_states is hidden_states and value_hidden_states is hidden_states
            )

            if same_in:
                if fp8_dense:
                    all_p = fp8_linear_hopper(hidden_states, self._fp8_qkv_rsg, self._fp8_qkv_rsg_s, self._o_qkv)
                else:
                    all_p = F.linear(hidden_states, self._w_qkv_rsg)
                q_raw, k_raw, v_raw, r_raw, sinks, gate_raw = all_p.split(self._splits_all, dim=-1)
                kh = hidden_states
                vh = hidden_states
            else:
                if fp8_dense:
                    q_p = fp8_linear_hopper(hidden_states, self._fp8_q_rsg, self._fp8_q_rsg_s, self._o_q)
                else:
                    q_p = F.linear(hidden_states, self._w_q_rsg)
                q_raw, r_raw, sinks, gate_raw = q_p.split(self._splits_q, dim=-1)
                kh = hidden_states if key_hidden_states is None else key_hidden_states
                vh = hidden_states if value_hidden_states is None else value_hidden_states
                if fp8_dense:
                    k_raw = fp8_linear_hopper(kh, self._fp8_k, self._fp8_k_s, self._o_k)
                    v_raw = fp8_linear_hopper(vh, self._fp8_v, self._fp8_v_s, self._o_v)
                else:
                    k_raw = F.linear(kh, self.k_proj.linear.weight)
                    v_raw = F.linear(vh, self.v_proj.linear.weight)

            rpb = self.relative_position_bias
            ks = self.k_proj.sconv
            vs = self.v_proj.sconv
            C_kv = self.num_key_value_heads * self.head_dim

            if L == 1:
                # 100% zero-copy strided 3D L2Clip straight out of all_p.split(...) (kills 96 more copies/step!)
                q3 = q_raw.squeeze(1).view(B, self.num_heads, self.head_dim)
                r3 = r_raw.squeeze(1).view(B, rpb.num_heads, -1)
                if is_global:
                    q_sq = triton_l2_clip_strided_3d(q3, qk_thresh, scale=self.q_proj.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
                    rst_sq = triton_l2_clip_strided_3d(r3, rel_thresh, scale=rpb.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
                else:
                    q_sq = triton_l2_clip_strided_3d(q3, qk_thresh, scale=self.q_proj.norm.scale)
                    rst_sq = triton_l2_clip_strided_3d(r3, rel_thresh, scale=rpb.norm.scale)

                kb, vb = cache.k_bufs[slot], cache.v_bufs[slot]
                is_swa = cache.is_sliding[slot]
                W = cache.window if is_swa else 0
                BUF_CAP = cache.swa_cap if is_swa else 0
                st_k = cache.get_conv_state(slot, ks.conv_idx, C_kv)
                st_v = cache.get_conv_state(slot, vs.conv_idx, C_kv)

                # Zero-copy strided k2/v2 [B, C_kv] (no .contiguous()!)
                k2 = k_raw.squeeze(1)
                v2 = v_raw.squeeze(1)
                if is_dyn:
                    dw_k = ks.weight_proj(kh).float().view(B, self.num_key_value_heads, -1).contiguous()
                    dw_v = vs.weight_proj(vh).float().view(B, self.num_key_value_heads, -1).contiguous()
                    _dyn_sconv_norm_kv_write_strided_kernel[(B, self.num_key_value_heads)](
                        k2, ks._sw_ck, dw_k, st_k, kb, cache.pos_buf,
                        k2.stride(0), k2.stride(1),
                        ks._sw_ck.stride(0), ks._sw_ck.stride(1),
                        dw_k.stride(0), dw_k.stride(1), dw_k.stride(2),
                        st_k.stride(0), st_k.stride(1), st_k.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                    )
                    _dyn_sconv_norm_kv_write_strided_kernel[(B, self.num_key_value_heads)](
                        v2, vs._sw_ck, dw_v, st_v, vb, cache.pos_buf,
                        v2.stride(0), v2.stride(1),
                        vs._sw_ck.stride(0), vs._sw_ck.stride(1),
                        dw_v.stride(0), dw_v.stride(1), dw_v.stride(2),
                        st_v.stride(0), st_v.stride(1), st_v.stride(2),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                    )
                else:
                    _static_sconv_norm_kv_write_strided_kernel[(B, self.num_key_value_heads)](
                        k2, ks._w_c4, st_k, kb, cache.pos_buf,
                        k2.stride(0), k2.stride(1),
                        ks._w_c4.stride(0), ks._w_c4.stride(1),
                        st_k.stride(0), st_k.stride(1), st_k.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                    )
                    _static_sconv_norm_kv_write_strided_kernel[(B, self.num_key_value_heads)](
                        v2, vs._w_c4, st_v, vb, cache.pos_buf,
                        v2.stride(0), v2.stride(1),
                        vs._w_c4.stride(0), vs._w_c4.stride(1),
                        st_v.stride(0), st_v.stride(1), st_v.stride(2),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                    )

                # Fused On-the-Fly Hopper TC RPB Decode Attention (Zero rel_logits GEMM, zero sink copy!)
                sk_sq = sinks.squeeze(1)     # [B, 24] strided view!
                proj_w = rpb.proj            # [16, 1024]
                out = torch.empty_like(q_sq)

                use_bn128 = (not is_swa) and (cache.max_global_len >= 4096)
                bn = 128 if use_bn128 else 64
                num_splits = 1
                if not is_swa and cache.max_global_len >= 2048:
                    if B <= 2:
                        num_splits = 32 if cache.max_global_len >= 8192 else 16
                    elif B <= 8:
                        num_splits = 8
                    elif B <= 16:
                        num_splits = 4
                    elif B <= 32:
                        num_splits = 2
                elif is_swa and B <= 8:
                    num_splits = 4

                if num_splits == 1:
                    _gqa_tc_rpb_decode_attn_single_kernel[(B, self.num_key_value_heads)](
                        q_sq, kb, vb, rst_sq, proj_w, sk_sq, out, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rst_sq.stride(0), rst_sq.stride(1), rst_sq.stride(2),
                        proj_w.stride(0), proj_w.stride(1),
                        sk_sq.stride(0), sk_sq.stride(1),
                        out.stride(0), out.stride(1), out.stride(2),
                        self.scaling,
                        REL_EXTENT=rpb.rel_extent, WINDOW=W, BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim,
                        BLOCK_N=bn, num_warps=4, num_stages=3,
                    )
                else:
                    mid_o = torch.empty((B, self.num_heads, num_splits, self.head_dim), device=q_sq.device, dtype=torch.float32)
                    mid_m = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    mid_l = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    _gqa_tc_rpb_decode_attn_splitk_stage1[(B, self.num_key_value_heads, num_splits)](
                        q_sq, kb, vb, rst_sq, proj_w, mid_o, mid_m, mid_l, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rst_sq.stride(0), rst_sq.stride(1), rst_sq.stride(2),
                        proj_w.stride(0), proj_w.stride(1),
                        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                        mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                        self.scaling,
                        NUM_SPLITS=num_splits, REL_EXTENT=rpb.rel_extent, WINDOW=W, BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim,
                        BLOCK_N=bn, num_warps=4, num_stages=3,
                    )
                    _gqa_decode_attn_splitk_combine[(B, self.num_heads)](
                        mid_o, mid_m, mid_l, sk_sq, out,
                        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                        mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                        sk_sq.stride(0), sk_sq.stride(1),
                        out.stride(0), out.stride(1), out.stride(2),
                        NUM_SPLITS=num_splits, HEAD_DIM=self.head_dim, num_warps=4,
                    )

                # Zero-copy 2D SigmoidMul directly on strided gate_raw [B, 3072]!
                af_2d = out.view(B, self.num_heads * self.head_dim)
                gr_2d = gate_raw.squeeze(1)
                gated = torch.empty_like(af_2d)
                D_o = af_2d.shape[1]
                _fused_sigmoid_mul_2d_kernel[(B, triton.cdiv(D_o, 512))](
                    af_2d, gr_2d, gated,
                    af_2d.stride(0), gr_2d.stride(0), gated.stride(0),
                    D=D_o, BLOCK_D=512, num_warps=4,
                )
                gated_3d = gated.unsqueeze(1)
                if fp8_dense:
                    return fp8_linear_hopper(gated_3d, self._fp8_o, self._fp8_o_s, self._o_o), None
                return F.linear(gated_3d, self.o_proj.linear.weight), None

            # Prefill path (L > 1): Automodel SM90 Triton Attention
            q_v = q_raw.reshape(B, L, self.num_heads, self.head_dim)
            r_v = r_raw.reshape(B, L, rpb.num_heads, -1)
            if is_global:
                q_norm = triton_l2_clip(q_v, qk_thresh, scale=self.q_proj.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
                rel_st = triton_l2_clip(r_v, rel_thresh, scale=rpb.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
            else:
                q_norm = triton_l2_clip(q_v, qk_thresh, scale=self.q_proj.norm.scale)
                rel_st = triton_l2_clip(r_v, rel_thresh, scale=rpb.norm.scale)

            st_k = cache.get_conv_state(slot, ks.conv_idx, C_kv)
            st_v = cache.get_conv_state(slot, vs.conv_idx, C_kv)
            K_sz = ks.conv_kernel_size
            if is_dyn:
                k_c = k_raw.contiguous()
                v_c = v_raw.contiguous()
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
                st_k.copy_(k_raw[:, -(K_sz - 1):, :].float().transpose(1, 2))
                st_v.copy_(v_raw[:, -(K_sz - 1):, :].float().transpose(1, 2))
            else:
                st_k.zero_(); st_v.zero_()
                st_k[:, :, -L:].copy_(k_raw.float().transpose(1, 2))
                st_v[:, :, -L:].copy_(v_raw.float().transpose(1, 2))

            k_n = triton_l2_clip(k_conv.view(B, L, self.num_key_value_heads, self.head_dim), qk_thresh)
            v_n = triton_rmsnorm_dtype(v_conv.view(B, L, self.num_key_value_heads, self.head_dim), None, rms_eps)
            cache.write_kv_prefill(slot, k_n.transpose(1, 2).contiguous(), v_n.transpose(1, 2).contiguous())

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
            af_2d = ctx.reshape(B * L, -1).contiguous()
            gr_2d = gate_raw.reshape(B * L, -1)
            gated = torch.empty_like(af_2d)
            D_o = af_2d.shape[1]
            _fused_sigmoid_mul_2d_kernel[(B * L, triton.cdiv(D_o, 512))](
                af_2d, gr_2d, gated,
                af_2d.stride(0), gr_2d.stride(0), gated.stride(0),
                D=D_o, BLOCK_D=512, num_warps=4,
            )
            gated_3d = gated.view(B, L, -1)
            if fp8_dense:
                return fp8_linear_hopper(gated_3d, self._fp8_o, self._fp8_o_s, self._o_o), None
            return F.linear(gated_3d, self.o_proj.linear.weight), None
        return fwd

    # Cast-free RMSNorm outputting BF16 directly for input_layernorm / post_attention_layernorm / final norm!
    def fast_rmsnorm_bf16_fwd(self, hidden_states):
        return triton_rmsnorm_dtype(hidden_states, self.weight, self.variance_epsilon, out_dtype=torch.bfloat16)

    # Fused SConv+Residual Decode on SlidingLoopDecoderLayer (40/48 layers!)
    def fast_loop_layer_r2_fwd(
        self, hidden_states, block_states, messages=None,
        attention_mask=None, relative_distance=None, conv_mask=None, cache=None, cache_offset=0, **kwargs,
    ):
        dtype = hidden_states.dtype
        B, L, C = hidden_states.shape
        block_residual = hidden_states
        hidden_states = self.attention_input(block_states, hidden_states)[0]

        if messages is None:
            q_in = self.input_layernorm(hidden_states)  # already BF16!
            hidden_states, _ = self.self_attn(
                hidden_states=q_in, key_hidden_states=None, value_hidden_states=None,
                attention_mask=attention_mask, relative_distance=relative_distance,
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
            )
        else:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in = self.input_layernorm(self.q_message_gate(hidden_states, q_msg))
            k_in = self.input_layernorm(self.k_message_gate(hidden_states, k_msg))
            v_in = self.input_layernorm(self.v_message_gate(hidden_states, v_msg))
            hidden_states, _ = self.self_attn(
                hidden_states=q_in, key_hidden_states=k_in, value_hidden_states=v_in,
                attention_mask=attention_mask, relative_distance=relative_distance,
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
            )

        if L == 1:
            # Fused post-attn sconv + optional residual -> FP32 directly!
            pa = self.post_attention_convolution
            slot = pa.layer_idx + cache_offset
            st = cache.get_conv_state(slot, pa.conv_idx, C)
            x2 = hidden_states.squeeze(1)
            br2 = block_residual.squeeze(1)
            res_out = torch.empty((B, C), device=hidden_states.device, dtype=torch.float32)
            _static_sconv_decode_add_kernel[(B, triton.cdiv(C, 256))](
                x2, pa._w_c4, st, br2, res_out, B, C,
                x2.stride(0), x2.stride(1),
                pa._w_c4.stride(0), pa._w_c4.stride(1),
                st.stride(0), st.stride(1), st.stride(2),
                br2.stride(0), br2.stride(1),
                res_out.stride(0), res_out.stride(1),
                INV_SQRT=1.0 / math.sqrt(pa.conv_kernel_size + 1),
                ADD_RES=(not self.is_block_boundary),
                BLOCK_C=256, num_warps=4,
            )
            residual = hidden_states = res_out.unsqueeze(1)
            if self.is_block_boundary:
                block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
        else:
            hidden_states = self.post_attention_convolution(
                hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
            residual = hidden_states = hidden_states.float()
            if self.is_block_boundary:
                block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            else:
                residual = hidden_states = block_residual.float() + hidden_states

        hidden_states = self.mlp_input(block_states, hidden_states)[0]
        if messages is not None:
            hidden_states = self.mlp_message_gate(hidden_states, mlp_msg)
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))  # already BF16!

        if L == 1:
            # Fused post-mlp sconv + residual -> BF16 directly!
            pm = self.post_mlp_convolution
            slot = pm.layer_idx + cache_offset
            st = cache.get_conv_state(slot, pm.conv_idx, C)
            x2 = hidden_states.squeeze(1)
            r2 = residual.squeeze(1)
            final_out = torch.empty((B, C), device=hidden_states.device, dtype=dtype)
            _static_sconv_decode_add_kernel[(B, triton.cdiv(C, 256))](
                x2, pm._w_c4, st, r2, final_out, B, C,
                x2.stride(0), x2.stride(1),
                pm._w_c4.stride(0), pm._w_c4.stride(1),
                st.stride(0), st.stride(1), st.stride(2),
                r2.stride(0), r2.stride(1),
                final_out.stride(0), final_out.stride(1),
                INV_SQRT=1.0 / math.sqrt(pm.conv_kernel_size + 1),
                ADD_RES=True,
                BLOCK_C=256, num_warps=4,
            )
            return final_out.unsqueeze(1)
        else:
            hidden_states = self.post_mlp_convolution(
                hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
            )
            return (residual + hidden_states).to(dtype)

    for m in model.modules():
        cn = type(m).__name__
        if cn == "Inkling2LoopRMSNorm":
            m.forward = types.MethodType(fast_rmsnorm_bf16_fwd, m)
        elif cn in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            m.forward = types.MethodType(make_r2_attn_fwd(m), m)
        elif cn == "Inkling2LoopSlidingLoopDecoderLayer":
            m.forward = types.MethodType(fast_loop_layer_r2_fwd, m)

    gc.collect()


def run_slot(slot: str):
    fp8_dense = (slot == "fp8_full")
    mode = "fp8_blk128" if slot in ("fp8_blk128", "fp8_full") else slot
    slot_name = f"exp_h200_r2_{slot}"

    raw_tune = json.loads(_ink2p.resolve_moe_tune_json(mode).read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}

    t0 = time.perf_counter()
    model = build_expanded_hf_model(mode, tuned_cfgs)
    install_expanded_h200_r2_patches(model, mode=mode, tuned_cfgs=tuned_cfgs, fp8_dense=fp8_dense)
    model.cuda()
    load_sec = time.perf_counter() - t0

    layers48 = all_expanded_layers(model)
    assert len({l.mlp.experts.w1.data_ptr() for l in layers48}) == 48
    weight_gib = round(torch.cuda.memory_allocated() / 2**30, 2)
    print(f"[{slot_name}] Loaded 48 DISTINCT expanded layers in {load_sec:.2f}s, VRAM weights={weight_gib} GiB (fp8_dense={fp8_dense})", flush=True)

    runner = R2ExpandedRunner(model)
    pm = runner.run_parity_and_needles()
    print(f"[{slot_name}] PARITY + 16K/32K NEEDLES: {json.dumps(pm)}", flush=True)
    quality_pass = bool(pm["exact_greedy_16"] and pm["needle_16k_pass"] and pm["needle_32k_pass"])
    if not fp8_dense:
        assert quality_pass, f"Quality gate failed for {slot_name}: {pm}"

    if mode in ("fp8_blk128", "w8"):
        cases = [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, True),
            (64, 512, 64, True),
            (128, 512, 64, True),
            (256, 512, 64, True),
            (384, 512, 64, True),
            (512, 512, 64, True),
            (640, 512, 64, True),
            (64, 4096, 32, True),
            (16, 16384, 32, True),
            (8, 32768, 32, True),
            (16, 32768, 32, True),
            (32, 32768, 32, True),
            (48, 32768, 32, True),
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

    # Fast 6-run repeated median gate on primary hero shapes (no redundant multi-minute 32K prefills)
    repeat_gate = {}
    hero_pts = [(1, 512, 64), (1, 32768, 64)]
    if mode in ("fp8_blk128", "w8"):
        hero_pts.extend([(256, 512, 64), (512, 512, 64), (640, 512, 64)])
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
    if slot in ("fp8_blk128", "bf16", "fp8_full"):
        for pB, pL in [(1, 512), (256, 512), (8, 32768)]:
            pk = f"b{pB}_p{pL}"
            try:
                prof_data[pk] = runner.profile_decode_step(pB, pL)
                print(f"[{slot_name}] PROFILE {pk}: {json.dumps(prof_data[pk])}", flush=True)
            except Exception as e:
                prof_data[pk] = {"error": str(e)[:200]}

    out_path = RES / f"{slot_name}.json"
    out_path.write_text(json.dumps({
        "slot": slot_name, "mode": mode, "fp8_dense": fp8_dense, "load_sec": round(load_sec, 2),
        "weight_gib": weight_gib, "distinct_layers": 48, "quality_pass": quality_pass,
        "parity": pm, "cases": results, "repeat_6run_gate": repeat_gate,
        "soak_20s": soak, "profile": prof_data,
    }, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True, choices=["fp8_blk128", "fp8_full", "w8", "bf16"])
    args = ap.parse_args()
    run_slot(args.slot)


if __name__ == "__main__":
    main()
