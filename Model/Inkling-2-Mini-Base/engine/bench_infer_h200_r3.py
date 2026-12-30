#!/usr/bin/env python3
"""H200 SM90 Inference Round 3 (Mega-Fused Hopper Engine for Inkling-2-Mini-Base):
  Builds on R2 (1.79x b1_p512, 2.75x b1_p32768, 4,896 tok/s @ b384) and adds:
  1. Mega-Fused Attention Linear Projection:
       - Non-message passes (24/48): Q+K+V+RPB+Sink+Gate in 1 GEMM [8576, 2304] (6 -> 1)
       - Message-gated passes (24/48): Q+RPB+Sink+Gate in 1 GEMM [6528, 2304] (4 -> 1)
  2. Single-Kernel Triton L2Clip / ScaledL2Clip / LogScaledL2Clip (kills ~900 eager ops/step)
  3. Fused Decode SConv/DynSConv + L2Clip(K)/RMSNorm(V) + Direct KV-Cache Write (5 kernels -> 2)
  4. Zero-Copy 2-Kernel Triton BlockAttnRes & MessageAttnRes (eliminates torch.cat copies!)
  5. Fused 2-Kernel Triton MessageGate (dual-RMSNorm-cat + tanh/blend epilogue, kills ~960 ops/step)
  6. Single-Kernel Triton GatedOProj (sigmoid*attn) + Single-Kernel Triton TopK8 Sigmoid Router
  7. Dedicated Low-M (M<=8) Zero-Padding Triton W8A16 MoE GEMV (fused Gate+Up+SoftcappedSwiGLU)
     + DeepSeek-V3 Block-Wise [128,128] FP8 W8A8 MoE + B=512 high-throughput sweep!
  8. Strict Acceptance Gate: 16/16 exact greedy parity vs ref_hf.pt + 16K & 32K Needle-in-a-Haystack!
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

from bench_infer_h200_r2 import (
    _gqa_decode_attn_single_kernel,
    _gqa_decode_attn_splitk_stage1,
    _gqa_decode_attn_splitk_combine,
    _static_sconv_decode_kernel,
    _dyn_sconv_prefill_kernel,
    triton_rmsnorm,
)

WORK = _ink2p.WORK
RES = WORK / "results" / "infer_r3"
R1_RES = WORK / "moe_tune"
TEXT_INIT = _ink2p.TEXT_INIT
BASE_RAW = _ink2p.BASE_RAW
REF_PATH = _ink2p.REF_PATH


# ---------------------------------------------------------------------------
# 1. Single-Kernel Triton L2Clip / ScaledL2Clip / LogScaledL2Clip
# ---------------------------------------------------------------------------
@triton.jit
def _fused_l2_clip_kernel(
    X_ptr, S_ptr, POS_ptr, OUT_ptr,
    M, L_POS,
    stride_xm, stride_xh, stride_xd,
    stride_sh, stride_sd,
    stride_om, stride_oh, stride_od,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    THRESH: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    LOG_ALPHA: tl.constexpr,
    LOG_FLOOR: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    m = pid // NUM_HEADS
    h = pid % NUM_HEADS
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HEAD_DIM

    x_bf = tl.load(X_ptr + m * stride_xm + h * stride_xh + offs * stride_xd, mask=mask, other=0.0)
    x = x_bf.to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(S_ptr + h * stride_sh + offs * stride_sd, mask=mask, other=1.0).to(tl.float32)
        x = x * sc

    norm = tl.sqrt(tl.sum(x * x, axis=0))
    fac = tl.minimum(THRESH / (norm + 1.0e-6), 1.0)
    y = x * fac

    if HAS_LOG_SCALE:
        # Match HF rounding boundary: to(input_dtype) before log_scale
        y = y.to(OUT_ptr.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS_ptr + (m % L_POS)).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / LOG_FLOOR, 1.0)
        tau = 1.0 + LOG_ALPHA * tl.log(ratio)
        y = y * tau

    tl.store(OUT_ptr + m * stride_om + h * stride_oh + offs * stride_od, y.to(OUT_ptr.dtype.element_ty), mask=mask)


def triton_l2_clip(x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None,
                   pos_ids: torch.Tensor | None = None, log_alpha: float = 0.0, log_floor: float = 8192.0) -> torch.Tensor:
    # x: [B, L, H, D]
    B, L, H, D = x.shape
    x_c = x.contiguous()
    out = torch.empty_like(x_c)
    x3 = x_c.view(B * L, H, D)
    o3 = out.view(B * L, H, D)
    BLOCK_D = triton.next_power_of_2(D)
    nw = 4 if BLOCK_D >= 128 else 2
    has_sc = scale is not None
    has_log = pos_ids is not None and log_alpha != 0.0
    pos_1d = pos_ids.reshape(-1).contiguous() if has_log else x_c
    l_pos = pos_1d.numel() if has_log else 1
    sc_t = scale.contiguous() if has_sc else x_c
    _fused_l2_clip_kernel[(B * L * H,)](
        x3, sc_t, pos_1d, o3,
        B * L, l_pos,
        x3.stride(0), x3.stride(1), x3.stride(2),
        sc_t.stride(0) if has_sc else 0, sc_t.stride(1) if has_sc else 0,
        o3.stride(0), o3.stride(1), o3.stride(2),
        NUM_HEADS=H, HEAD_DIM=D, THRESH=threshold,
        HAS_SCALE=has_sc, HAS_LOG_SCALE=has_log,
        LOG_ALPHA=log_alpha, LOG_FLOOR=log_floor,
        BLOCK_D=BLOCK_D, num_warps=nw,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Fused Decode SConv/DynSConv + L2Clip(K)/RMSNorm(V) + Direct KV Write!
# ---------------------------------------------------------------------------
@triton.jit
def _static_sconv_norm_kv_write_kernel(
    X_ptr, W_ptr, ST_ptr, KV_ptr, POS_ptr,
    stride_xb, stride_xc,
    stride_wc, stride_wk,
    stride_sb, stride_sc, stride_sk,
    stride_kvb, stride_kvh, stride_kvn, stride_kvd,
    INV_SQRT: tl.constexpr,
    NORM_MODE: tl.constexpr,  # 1=L2Clip(K), 2=UnweightedRMSNorm(V)
    THRESH: tl.constexpr,
    EPS: tl.constexpr,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_c = h * HEAD_DIM + offs_d

    xt = tl.load(X_ptr + b * stride_xb + offs_c * stride_xc).to(tl.float32)
    w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk).to(tl.float32)
    w1 = tl.load(W_ptr + offs_c * stride_wc + 1 * stride_wk).to(tl.float32)
    w2 = tl.load(W_ptr + offs_c * stride_wc + 2 * stride_wk).to(tl.float32)
    w3 = tl.load(W_ptr + offs_c * stride_wc + 3 * stride_wk).to(tl.float32)

    s_base = ST_ptr + b * stride_sb + offs_c * stride_sc
    s0 = tl.load(s_base + 0 * stride_sk).to(tl.float32)
    s1 = tl.load(s_base + 1 * stride_sk).to(tl.float32)
    s2 = tl.load(s_base + 2 * stride_sk).to(tl.float32)

    tl.store(s_base + 0 * stride_sk, s1)
    tl.store(s_base + 1 * stride_sk, s2)
    tl.store(s_base + 2 * stride_sk, xt)

    y = ((s0 * w0 + s1 * w1 + s2 * w2 + xt * w3 + xt) * INV_SQRT).to(KV_ptr.dtype.element_ty).to(tl.float32)

    if NORM_MODE == 1:
        norm = tl.sqrt(tl.sum(y * y, axis=0))
        y = y * tl.minimum(THRESH / (norm + 1.0e-6), 1.0)
    else:
        rstd = tl.rsqrt(tl.sum(y * y, axis=0) / HEAD_DIM + EPS)
        y = y * rstd

    pos = tl.load(POS_ptr)
    phys = (pos % WINDOW) if WINDOW > 0 else pos
    tl.store(KV_ptr + b * stride_kvb + h * stride_kvh + phys * stride_kvn + offs_d * stride_kvd, y.to(KV_ptr.dtype.element_ty))


@triton.jit
def _dyn_sconv_norm_kv_write_kernel(
    X_ptr, SW_ptr, DW_ptr, ST_ptr, KV_ptr, POS_ptr,
    stride_xb, stride_xc,
    stride_swc, stride_swk,
    stride_dwb, stride_dwh, stride_dwk,
    stride_sb, stride_sc, stride_sk,
    stride_kvb, stride_kvh, stride_kvn, stride_kvd,
    INV_SQRT: tl.constexpr,
    NORM_MODE: tl.constexpr,  # 1=L2Clip(K), 2=UnweightedRMSNorm(V)
    THRESH: tl.constexpr,
    EPS: tl.constexpr,
    WINDOW: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_c = h * HEAD_DIM + offs_d

    xt = tl.load(X_ptr + b * stride_xb + offs_c * stride_xc).to(tl.float32)
    sw_base = SW_ptr + offs_c * stride_swc
    dw_base = DW_ptr + b * stride_dwb + h * stride_dwh

    w0 = tl.load(sw_base + 0 * stride_swk).to(tl.float32) + tl.load(dw_base + 0 * stride_dwk).to(tl.float32)
    w1 = tl.load(sw_base + 1 * stride_swk).to(tl.float32) + tl.load(dw_base + 1 * stride_dwk).to(tl.float32)
    w2 = tl.load(sw_base + 2 * stride_swk).to(tl.float32) + tl.load(dw_base + 2 * stride_dwk).to(tl.float32)
    w3 = tl.load(sw_base + 3 * stride_swk).to(tl.float32) + tl.load(dw_base + 3 * stride_dwk).to(tl.float32)

    s_base = ST_ptr + b * stride_sb + offs_c * stride_sc
    s0 = tl.load(s_base + 0 * stride_sk).to(tl.float32)
    s1 = tl.load(s_base + 1 * stride_sk).to(tl.float32)
    s2 = tl.load(s_base + 2 * stride_sk).to(tl.float32)

    tl.store(s_base + 0 * stride_sk, s1)
    tl.store(s_base + 1 * stride_sk, s2)
    tl.store(s_base + 2 * stride_sk, xt)

    y = ((xt * w0 + s2 * w1 + s1 * w2 + s0 * w3 + xt) * INV_SQRT).to(KV_ptr.dtype.element_ty).to(tl.float32)

    if NORM_MODE == 1:
        norm = tl.sqrt(tl.sum(y * y, axis=0))
        y = y * tl.minimum(THRESH / (norm + 1.0e-6), 1.0)
    else:
        rstd = tl.rsqrt(tl.sum(y * y, axis=0) / HEAD_DIM + EPS)
        y = y * rstd

    pos = tl.load(POS_ptr)
    phys = (pos % WINDOW) if WINDOW > 0 else pos
    tl.store(KV_ptr + b * stride_kvb + h * stride_kvh + phys * stride_kvn + offs_d * stride_kvd, y.to(KV_ptr.dtype.element_ty))


# ---------------------------------------------------------------------------
# 3. Zero-Copy 2-Kernel Triton BlockAttnRes & MessageAttnRes
# ---------------------------------------------------------------------------
@triton.jit
def _attnres_stage1_q1_kernel(
    BLK_ptr, PART_ptr, Q_ptr, NORM_ptr, SC_ptr,
    stride_bm, stride_bs, stride_bh,
    stride_pm, stride_ph,
    stride_nm, stride_ns, stride_nh,
    stride_sm, stride_ss,
    S_PREV: tl.constexpr,
    H: tl.constexpr,
    INV_SQRT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    s = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if s < S_PREV:
        x = tl.load(BLK_ptr + m * stride_bm + s * stride_bs + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(PART_ptr + m * stride_pm + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)

    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + 1.0e-6)
    xn = x * rstd
    tl.store(NORM_ptr + m * stride_nm + s * stride_ns + offs * stride_nh, xn, mask=mask)

    q = tl.load(Q_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sc = tl.sum(xn * q, axis=0) * INV_SQRT_H
    tl.store(SC_ptr + m * stride_sm + s * stride_ss, sc)


@triton.jit
def _attnres_stage2_q1_kernel(
    NORM_ptr, SC_ptr, OUT_ptr,
    stride_nm, stride_ns, stride_nh,
    stride_sm, stride_ss,
    stride_om, stride_oh,
    S_TOT: tl.constexpr,
    S_POW2: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H

    offs_s = tl.arange(0, S_POW2)
    mask_s = offs_s < S_TOT
    sc = tl.load(SC_ptr + m * stride_sm + offs_s * stride_ss, mask=mask_s, other=-1.0e9)
    mx = tl.max(sc, axis=0)
    ex = tl.where(mask_s, tl.exp(sc - mx), 0.0)
    w = ex / tl.sum(ex, axis=0)

    # Accumulate weighted sum over S_TOT
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(S_TOT):
        ws = tl.sum(tl.where(offs_s == s, w, 0.0), axis=0)
        v = tl.load(NORM_ptr + m * stride_nm + s * stride_ns + offs_h * stride_nh, mask=mask_h, other=0.0)
        acc += ws * v
    tl.store(OUT_ptr + m * stride_om + offs_h * stride_oh, acc, mask=mask_h)


@triton.jit
def _attnres_stage1_q4_kernel(
    BLK_ptr, PART_ptr, Q_ptr, NORM_ptr, SC_ptr,
    stride_bm, stride_bs, stride_bh,
    stride_pm, stride_ph,
    stride_qq, stride_qh,
    stride_nm, stride_ns, stride_nh,
    stride_sm, stride_sq, stride_ss,
    S_PREV: tl.constexpr,
    H: tl.constexpr,
    INV_SQRT_H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    s = tl.program_id(1)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    if s < S_PREV:
        x = tl.load(BLK_ptr + m * stride_bm + s * stride_bs + offs * stride_bh, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(PART_ptr + m * stride_pm + offs * stride_ph, mask=mask, other=0.0).to(tl.float32)

    rstd = tl.rsqrt(tl.sum(x * x, axis=0) / H + 1.0e-6)
    xn = x * rstd
    tl.store(NORM_ptr + m * stride_nm + s * stride_ns + offs * stride_nh, xn, mask=mask)

    for q_idx in tl.static_range(4):
        q = tl.load(Q_ptr + q_idx * stride_qq + offs * stride_qh, mask=mask, other=0.0).to(tl.float32)
        sc = tl.sum(xn * q, axis=0) * INV_SQRT_H
        tl.store(SC_ptr + m * stride_sm + q_idx * stride_sq + s * stride_ss, sc)


@triton.jit
def _attnres_stage2_q4_kernel(
    NORM_ptr, SC_ptr, OUT_ptr,
    stride_nm, stride_ns, stride_nh,
    stride_sm, stride_sq, stride_ss,
    stride_om, stride_oq, stride_oh,
    S_TOT: tl.constexpr,
    S_POW2: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    offs_s = tl.arange(0, S_POW2)
    mask_s = offs_s < S_TOT

    # Load 4 query weight vectors in registers
    sc0 = tl.load(SC_ptr + m * stride_sm + 0 * stride_sq + offs_s * stride_ss, mask=mask_s, other=-1.0e9)
    sc1 = tl.load(SC_ptr + m * stride_sm + 1 * stride_sq + offs_s * stride_ss, mask=mask_s, other=-1.0e9)
    sc2 = tl.load(SC_ptr + m * stride_sm + 2 * stride_sq + offs_s * stride_ss, mask=mask_s, other=-1.0e9)
    sc3 = tl.load(SC_ptr + m * stride_sm + 3 * stride_sq + offs_s * stride_ss, mask=mask_s, other=-1.0e9)

    e0 = tl.where(mask_s, tl.exp(sc0 - tl.max(sc0, axis=0)), 0.0)
    w0 = e0 / tl.sum(e0, axis=0)
    e1 = tl.where(mask_s, tl.exp(sc1 - tl.max(sc1, axis=0)), 0.0)
    w1 = e1 / tl.sum(e1, axis=0)
    e2 = tl.where(mask_s, tl.exp(sc2 - tl.max(sc2, axis=0)), 0.0)
    w2 = e2 / tl.sum(e2, axis=0)
    e3 = tl.where(mask_s, tl.exp(sc3 - tl.max(sc3, axis=0)), 0.0)
    w3 = e3 / tl.sum(e3, axis=0)

    a0 = tl.zeros([BLOCK_H], dtype=tl.float32)
    a1 = tl.zeros([BLOCK_H], dtype=tl.float32)
    a2 = tl.zeros([BLOCK_H], dtype=tl.float32)
    a3 = tl.zeros([BLOCK_H], dtype=tl.float32)

    for s in tl.static_range(S_TOT):
        v = tl.load(NORM_ptr + m * stride_nm + s * stride_ns + offs_h * stride_nh, mask=mask_h, other=0.0)
        m_s = (offs_s == s)
        a0 += tl.sum(tl.where(m_s, w0, 0.0), axis=0) * v
        a1 += tl.sum(tl.where(m_s, w1, 0.0), axis=0) * v
        a2 += tl.sum(tl.where(m_s, w2, 0.0), axis=0) * v
        a3 += tl.sum(tl.where(m_s, w3, 0.0), axis=0) * v

    ob = OUT_ptr + m * stride_om + offs_h * stride_oh
    tl.store(ob + 0 * stride_oq, a0, mask=mask_h)
    tl.store(ob + 1 * stride_oq, a1, mask=mask_h)
    tl.store(ob + 2 * stride_oq, a2, mask=mask_h)
    tl.store(ob + 3 * stride_oq, a3, mask=mask_h)


def triton_block_attnres_q1(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    B, L, S_prev, H = block_states.shape
    M = B * L
    if S_prev == 0:
        return triton_rmsnorm(partial.float(), None, 1.0e-6)
    S_tot = S_prev + 1
    S_pow2 = max(2, triton.next_power_of_2(S_tot))
    blk = block_states.contiguous().view(M, S_prev, H)
    part = partial.contiguous().view(M, H)
    q1 = query.float().contiguous().view(H)
    norm_buf = torch.empty((M, S_tot, H), device=partial.device, dtype=torch.float32)
    sc_buf = torch.empty((M, S_tot), device=partial.device, dtype=torch.float32)
    out = torch.empty((M, H), device=partial.device, dtype=torch.float32)
    BLOCK_H = triton.next_power_of_2(H)
    _attnres_stage1_q1_kernel[(M, S_tot)](
        blk, part, q1, norm_buf, sc_buf,
        blk.stride(0), blk.stride(1), blk.stride(2),
        part.stride(0), part.stride(1),
        norm_buf.stride(0), norm_buf.stride(1), norm_buf.stride(2),
        sc_buf.stride(0), sc_buf.stride(1),
        S_PREV=S_prev, H=H, INV_SQRT_H=(H ** -0.5), BLOCK_H=BLOCK_H, num_warps=8,
    )
    _attnres_stage2_q1_kernel[(M, triton.cdiv(H, 256))](
        norm_buf, sc_buf, out,
        norm_buf.stride(0), norm_buf.stride(1), norm_buf.stride(2),
        sc_buf.stride(0), sc_buf.stride(1),
        out.stride(0), out.stride(1),
        S_TOT=S_tot, S_POW2=S_pow2, H=H, BLOCK_H=256, num_warps=4,
    )
    return out.view(B, L, H)


def triton_msg_attnres_q4(block_states: torch.Tensor, partial: torch.Tensor, query_4h: torch.Tensor) -> torch.Tensor:
    B, L, S_prev, H = block_states.shape
    M = B * L
    S_tot = S_prev + 1
    S_pow2 = max(2, triton.next_power_of_2(S_tot))
    blk = block_states.contiguous().view(M, S_prev, H)
    part = partial.contiguous().view(M, H)
    q4 = query_4h.float().contiguous()
    norm_buf = torch.empty((M, S_tot, H), device=partial.device, dtype=torch.float32)
    sc_buf = torch.empty((M, 4, S_tot), device=partial.device, dtype=torch.float32)
    out = torch.empty((M, 4, H), device=partial.device, dtype=torch.float32)
    BLOCK_H = triton.next_power_of_2(H)
    _attnres_stage1_q4_kernel[(M, S_tot)](
        blk, part, q4, norm_buf, sc_buf,
        blk.stride(0), blk.stride(1), blk.stride(2),
        part.stride(0), part.stride(1),
        q4.stride(0), q4.stride(1),
        norm_buf.stride(0), norm_buf.stride(1), norm_buf.stride(2),
        sc_buf.stride(0), sc_buf.stride(1), sc_buf.stride(2),
        S_PREV=S_prev, H=H, INV_SQRT_H=(H ** -0.5), BLOCK_H=BLOCK_H, num_warps=8,
    )
    _attnres_stage2_q4_kernel[(M, triton.cdiv(H, 256))](
        norm_buf, sc_buf, out,
        norm_buf.stride(0), norm_buf.stride(1), norm_buf.stride(2),
        sc_buf.stride(0), sc_buf.stride(1), sc_buf.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        S_TOT=S_tot, S_POW2=S_pow2, H=H, BLOCK_H=256, num_warps=4,
    )
    return out.view(B, L, 4, H)


# ---------------------------------------------------------------------------
# 4. Fused 2-Kernel Triton MessageGate + GatedOProj + TopK8 Sigmoid Router
# ---------------------------------------------------------------------------
@triton.jit
def _dual_rmsnorm_cat_bf16_kernel(
    H_ptr, M_ptr, OUT_ptr,
    stride_hm, stride_mm, stride_om,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(H_ptr + row * stride_hm + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + row * stride_mm + offs, mask=mask, other=0.0).to(tl.float32)
    hn = h * tl.rsqrt(tl.sum(h * h, axis=0) / H + EPS)
    mn = m * tl.rsqrt(tl.sum(m * m, axis=0) / H + EPS)
    ob = OUT_ptr + row * stride_om
    tl.store(ob + offs, hn.to(tl.bfloat16), mask=mask)
    tl.store(ob + H + offs, mn.to(tl.bfloat16), mask=mask)


@triton.jit
def _msggate_apply_kernel(
    H_ptr, M_ptr, FM_ptr, OUT_ptr,
    stride_hm, stride_mm, stride_fmm, stride_om,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(H_ptr + row * stride_hm + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + row * stride_mm + offs, mask=mask, other=0.0).to(tl.float32)
    fmb = FM_ptr + row * stride_fmm
    fg = tl.extra.cuda.libdevice.tanh(tl.load(fmb + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tl.extra.cuda.libdevice.tanh(tl.load(fmb + H + offs, mask=mask, other=0.0).to(tl.float32))
    out = (1.0 - fg) * h + mg * m
    tl.store(OUT_ptr + row * stride_om + offs, out, mask=mask)


@triton.jit
def _fused_sigmoid_mul_kernel(
    A_ptr, G_ptr, OUT_ptr,
    N_ELEMS,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N_ELEMS
    a = tl.load(A_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(g)
    tl.store(OUT_ptr + offs, y.to(OUT_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _topk8_sigmoid_router_kernel(
    LOGITS_ptr, BIAS_ptr, W_ptr, IDX_ptr,
    stride_lm, stride_wm, stride_im,
    ROUTE_SCALE: tl.constexpr,
    E: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, E)
    logits = tl.load(LOGITS_ptr + row * stride_lm + offs).to(tl.float32)
    bias = tl.load(BIAS_ptr + offs).to(tl.float32)
    scores = tl.sigmoid(logits)
    biased = scores + bias

    # Extract top-8 iteratively in registers (E=128 fits in 2 warps!)
    wb = W_ptr + row * stride_wm
    ib = IDX_ptr + row * stride_im
    w_sum = 0.0
    for k in tl.static_range(8):
        idx = tl.argmax(biased, axis=0)
        wk = tl.sum(tl.where(offs == idx, scores, 0.0), axis=0)
        tl.store(ib + k, idx.to(tl.int64))
        tl.store(wb + k, wk)
        w_sum += wk
        biased = tl.where(offs == idx, -1.0e9, biased)

    inv = ROUTE_SCALE / (w_sum + 1.0e-20)
    offs_k = tl.arange(0, 8)
    ws = tl.load(wb + offs_k) * inv
    tl.store(wb + offs_k, ws)


# ---------------------------------------------------------------------------
# 5. Dedicated Low-M (M <= 8) Zero-Padding Triton W8A16 MoE GEMV!
# ---------------------------------------------------------------------------
@triton.jit
def _w8_moe_gemv_gate_up_swiglu_kernel(
    X_ptr, W1_ptr, S1_ptr, TOPK_IDS_ptr, C2_ptr,
    stride_xm,
    stride_w1e, stride_w1n, stride_w1k,
    stride_s1e, stride_s1n,
    stride_c2mk,
    H: tl.constexpr,
    N: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_mk = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_mk // 8
    e = tl.load(TOPK_IDS_ptr + pid_mk).to(tl.int64)

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_k_init = tl.arange(0, BLOCK_K)

    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    w1_e = W1_ptr + e * stride_w1e
    x_m = X_ptr + m * stride_xm

    for k0 in range(0, H, BLOCK_K):
        offs_k = k0 + offs_k_init
        xv = tl.load(x_m + offs_k).to(tl.float32)
        wg = tl.load(w1_e + offs_n[:, None] * stride_w1n + offs_k[None, :] * stride_w1k, mask=mask_n[:, None], other=0).to(tl.float32)
        wu = tl.load(w1_e + (N + offs_n[:, None]) * stride_w1n + offs_k[None, :] * stride_w1k, mask=mask_n[:, None], other=0).to(tl.float32)
        acc_g += tl.sum(wg * xv[None, :], axis=1)
        acc_u += tl.sum(wu * xv[None, :], axis=1)

    sg = tl.load(S1_ptr + e * stride_s1e + offs_n * stride_s1n, mask=mask_n, other=0.0)
    su = tl.load(S1_ptr + e * stride_s1e + (N + offs_n) * stride_s1n, mask=mask_n, other=0.0)
    g = acc_g * sg
    u = acc_u * su

    g_c = GATE_CAP * tl.extra.cuda.libdevice.tanh(g / GATE_CAP)
    u_c = UP_CAP * tl.extra.cuda.libdevice.tanh(u / UP_CAP)
    y = (g_c * tl.sigmoid(g)) * u_c
    tl.store(C2_ptr + pid_mk * stride_c2mk + offs_n, y.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _w8_moe_gemv_down_kernel(
    C2_ptr, W2_ptr, S2_ptr, TOPK_IDS_ptr, TOPK_W_ptr, C3_ptr,
    stride_c2mk,
    stride_w2e, stride_w2h, stride_w2k,
    stride_s2e, stride_s2h,
    stride_c3mk,
    N: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_mk = tl.program_id(0)
    pid_h = tl.program_id(1)
    e = tl.load(TOPK_IDS_ptr + pid_mk).to(tl.int64)
    tw = tl.load(TOPK_W_ptr + pid_mk).to(tl.float32)

    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    offs_k_init = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    w2_e = W2_ptr + e * stride_w2e
    c2_mk = C2_ptr + pid_mk * stride_c2mk

    for k0 in range(0, N, BLOCK_K):
        offs_k = k0 + offs_k_init
        cv = tl.load(c2_mk + offs_k).to(tl.float32)
        w2 = tl.load(w2_e + offs_h[:, None] * stride_w2h + offs_k[None, :] * stride_w2k, mask=mask_h[:, None], other=0).to(tl.float32)
        acc += tl.sum(w2 * cv[None, :], axis=1)

    s2 = tl.load(S2_ptr + e * stride_s2e + offs_h * stride_s2h, mask=mask_h, other=0.0)
    out = acc * s2 * tw
    tl.store(C3_ptr + pid_mk * stride_c3mk + offs_h, out, mask=mask_h)


@triton.jit
def _sum_topk8_to_bf16_kernel(
    C3_ptr, OUT_ptr,
    stride_c3m, stride_c3k, stride_om,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H
    base = C3_ptr + m * stride_c3m + offs
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(8):
        acc += tl.load(base + k * stride_c3k, mask=mask, other=0.0)
    tl.store(OUT_ptr + m * stride_om + offs, acc.to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------
# 6. DeepSeek-V3 Block-Wise [128, 128] FP8 Quant & SoftcappedSwiGLU Kernels
# ---------------------------------------------------------------------------
@triton.jit
def _fp8_quant_group128_kernel(
    X_ptr, Q_ptr, S_ptr,
    stride_xm, stride_qm, stride_sm,
    NG: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // NG
    g = pid % NG
    offs = g * 128 + tl.arange(0, 128)
    x = tl.load(X_ptr + row * stride_xm + offs).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    sc = tl.maximum(amax / 448.0, 1.0e-12)
    q = tl.clamp(x / sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q_ptr + row * stride_qm + offs, q)
    tl.store(S_ptr + row * stride_sm + g, sc)


@triton.jit
def _softcapped_swiglu_to_fp8_group128_kernel(
    C1_ptr, Q_ptr, S_ptr,
    N: tl.constexpr,
    NG: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // NG
    g_idx = pid % NG
    offs = g_idx * 128 + tl.arange(0, 128)
    base = row * (2 * N)
    g = tl.load(C1_ptr + base + offs).to(tl.float32)
    u = tl.load(C1_ptr + base + N + offs).to(tl.float32)
    g_c = GATE_CAP * tl.extra.cuda.libdevice.tanh(g / GATE_CAP)
    u_c = UP_CAP * tl.extra.cuda.libdevice.tanh(u / UP_CAP)
    y = (g_c * tl.sigmoid(g)) * u_c
    amax = tl.max(tl.abs(y), axis=0)
    sc = tl.maximum(amax / 448.0, 1.0e-12)
    q = tl.clamp(y / sc, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q_ptr + row * N + offs, q)
    tl.store(S_ptr + row * NG + g_idx, sc)


def triton_quant_fp8_g128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, K = x.shape
    NG = K // 128
    xc = x.contiguous()
    q = torch.empty((M, K), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, NG), device=x.device, dtype=torch.float32)
    _fp8_quant_group128_kernel[(M * NG,)](xc, q, s, xc.stride(0), q.stride(0), s.stride(0), NG=NG, num_warps=4)
    return q, s


def triton_softcapped_swiglu_fp8_g128(c1: torch.Tensor, gate_cap: float, up_cap: float) -> tuple[torch.Tensor, torch.Tensor]:
    M, N2 = c1.shape
    N = N2 // 2
    NG = N // 128
    c1c = c1.contiguous()
    q = torch.empty((M, N), device=c1.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, NG), device=c1.device, dtype=torch.float32)
    _softcapped_swiglu_to_fp8_group128_kernel[(M * NG,)](
        c1c, q, s, N=N, NG=NG, GATE_CAP=gate_cap, UP_CAP=up_cap, num_warps=4
    )
    return q, s


# ---------------------------------------------------------------------------
# 7. H200 R3 MoE Drop-In (W8A16 + Low-M GEMV | BF16 | FP8 Blockwise [128,128])
# ---------------------------------------------------------------------------
class H200R3MoE(nn.Module):
    def __init__(self, orig_experts, mode: str, tuned_cfgs: dict, gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.mode = mode  # "w8" | "bf16" | "fp8_blk128"
        self.tuned_cfgs = tuned_cfgs
        self.gate_cap = gate_cap
        self.up_cap = up_cap

        gu = orig_experts.gate_up_proj.detach().to(torch.bfloat16)  # [E, 2N, H]
        dn = orig_experts.down_proj.detach().to(torch.bfloat16)     # [E, H, N]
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
            # DeepSeek-V3 128x128 block-wise FP8 quantization (H=2304=18*128, N=1152=9*128)
            gu_b = gu.float().view(E, N2 // 128, 128, H // 128, 128)
            s1 = (gu_b.abs().amax(dim=(2, 4)) / 448.0).clamp(min=1e-12)  # [E, 18, 18]
            w1 = (gu_b / s1[:, :, None, :, None]).clamp(-448.0, 448.0).reshape(E, N2, H).to(torch.float8_e4m3fn).contiguous()
            dn_b = dn.float().view(E, H // 128, 128, N // 128, 128)
            s2 = (dn_b.abs().amax(dim=(2, 4)) / 448.0).clamp(min=1e-12)  # [E, 18, 9]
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

    def _run_low_m_w8_gemv(self, hs: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        M, H = hs.shape
        N = self.w2.size(2)
        hs_c = hs.contiguous()
        ids_flat = topk_ids.contiguous().view(-1)
        tw_flat = topk_w.to(torch.float32).contiguous().view(-1)
        c2 = torch.empty((M * 8, N), device=hs.device, dtype=torch.bfloat16)
        c3 = torch.empty((M, 8, H), device=hs.device, dtype=torch.float32)
        out = torch.empty((M, H), device=hs.device, dtype=torch.bfloat16)

        _w8_moe_gemv_gate_up_swiglu_kernel[(M * 8, triton.cdiv(N, 32))](
            hs_c, self.w1, self.w1_scale, ids_flat, c2,
            hs_c.stride(0),
            self.w1.stride(0), self.w1.stride(1), self.w1.stride(2),
            self.w1_scale.stride(0), self.w1_scale.stride(1),
            c2.stride(0),
            H=H, N=N, GATE_CAP=self.gate_cap, UP_CAP=self.up_cap,
            BLOCK_N=32, BLOCK_K=128, num_warps=4,
        )
        _w8_moe_gemv_down_kernel[(M * 8, triton.cdiv(H, 32))](
            c2, self.w2, self.w2_scale, ids_flat, tw_flat, c3.view(M * 8, H),
            c2.stride(0),
            self.w2.stride(0), self.w2.stride(1), self.w2.stride(2),
            self.w2_scale.stride(0), self.w2_scale.stride(1),
            H,
            N=N, H=H, BLOCK_H=32, BLOCK_K=128, num_warps=4,
        )
        _sum_topk8_to_bf16_kernel[(M, triton.cdiv(H, 256))](
            c3, out,
            c3.stride(0), c3.stride(1), out.stride(0),
            H=H, BLOCK_H=256, num_warps=4,
        )
        return out

    def _run_chunk(self, hs: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
        M = hs.size(0)
        if self.mode == "w8" and M <= 8:
            return self._run_low_m_w8_gemv(hs, topk_ids, topk_w)

        from bench_infer_r2 import triton_softcapped_swiglu
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            _prepare_expert_assignment,
            dispatch_fused_moe_kernel,
        )
        E, N2, _ = self.w1.size()
        K = self.w2.size(1)
        top_k = topk_ids.size(1)
        cfg = self._pick_cfg(M)
        use_w8 = (self.mode == "w8")
        use_fp8_blk = (self.mode == "fp8_blk128")
        bshape = [128, 128] if use_fp8_blk else None

        c1 = torch.empty((M, top_k, N2), device=hs.device, dtype=hs.dtype)
        c3 = torch.empty((M, top_k, K), device=hs.device, dtype=hs.dtype)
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
        return c3.sum(dim=1)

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
# 8. Install H200 R3 Mega-Fused Patches onto Inkling2LoopForCausalLM
# ---------------------------------------------------------------------------
def install_h200_r3_patches(model, mode: str, tuned_cfgs: dict):
    import nemo_automodel.components.models.inkling2.triton_attention as ta
    from nemo_automodel.components.models.inkling2.triton_attention import relative_attention as am_triton_attn

    ta._LAUNCH["forward"] = (128, 64, 8, 3)

    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)
    qk_thresh = float(model.config.qk_l2_clip_threshold)
    rel_thresh = float(model.config.rel_l2_clip_threshold)
    log_alpha = float(model.config.log_scaling_alpha)
    log_floor = float(model.config.log_scaling_n_floor)
    rms_eps = float(model.config.rms_norm_eps)

    # A) MoE drop-in
    for layer in model.model.layers:
        orig = layer.mlp.experts
        layer.mlp.experts = H200R3MoE(orig, mode=mode, tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap)
        del orig
    gc.collect()

    # B) Single-kernel Triton RMSNorm
    def fast_rmsnorm_fwd(self, hidden_states):
        return triton_rmsnorm(hidden_states, self.weight, self.variance_epsilon)

    def fast_unweighted_rmsnorm_fwd(self, hidden_states):
        return triton_rmsnorm(hidden_states, None, self.variance_epsilon)

    # C) Single-kernel Triton L2Clip / ScaledL2Clip / LogScaledL2Clip
    def fast_l2_clip_fwd(self, hidden_states):
        return triton_l2_clip(hidden_states, self.threshold)

    def fast_scaled_l2_clip_fwd(self, hidden_states, position_ids=None):
        return triton_l2_clip(hidden_states, self.threshold, scale=self.scale)

    def fast_log_scaled_l2_clip_fwd(self, hidden_states, position_ids):
        return triton_l2_clip(
            hidden_states, self.l2_clip.threshold, scale=self.scale,
            pos_ids=position_ids, log_alpha=self.log_scale.log_scaling_alpha,
            log_floor=self.log_scale.log_scaling_n_floor,
        )

    # D) Single-kernel Triton post-attn/post-mlp Static SConv
    def make_triton_sconv_fwd(mod):
        w_c4 = mod.conv1d.weight.detach().float().squeeze(1).contiguous()
        mod.register_buffer("_w_c4", w_c4)
        inv_sqrt = 1.0 / math.sqrt(mod.conv_kernel_size + 1)

        def fwd(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            B, L, C = hidden_states.shape
            st = cache.get_conv_state(slot, self.conv_idx, C)
            if L == 1:
                x2 = hidden_states.squeeze(1).contiguous()
                out = torch.empty_like(x2)
                _static_sconv_decode_kernel[(B, triton.cdiv(C, 256))](
                    x2, self._w_c4, st, out, B, C,
                    x2.stride(0), x2.stride(1),
                    self._w_c4.stride(0), self._w_c4.stride(1),
                    st.stride(0), st.stride(1), st.stride(2),
                    out.stride(0), out.stride(1),
                    INV_SQRT=inv_sqrt, BLOCK_C=256, num_warps=4,
                )
                return out.unsqueeze(1)
            else:
                x_t = hidden_states.float().transpose(1, 2).contiguous()
                out_t = F.conv1d(x_t, self.conv1d.weight.float(), padding=self.conv_kernel_size - 1, groups=C)[..., :L]
                if L >= self.conv_kernel_size - 1:
                    st.copy_(x_t[:, :, -(self.conv_kernel_size - 1):])
                else:
                    st.zero_()
                    st[:, :, -L:].copy_(x_t)
                return ((out_t.transpose(1, 2) + hidden_states.float()) * inv_sqrt).to(hidden_states.dtype)
        return fwd

    # E) Zero-Copy 2-Kernel Triton BlockAttnRes & MessageAttnRes
    def fast_block_attnres_fwd(self, block_states, partial_block_states):
        if self.query.ndim == 1:
            return (triton_block_attnres_q1(block_states, partial_block_states, self.query),)
        # fallback for multi-query if any
        stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked = triton_rmsnorm(stacked, None, 1.0e-6)
        H = stacked.shape[-1]
        q = self.query.float().view(-1, H)
        scores = torch.matmul(stacked, q.T).transpose(-1, -2) * (H ** -0.5)
        out = torch.matmul(F.softmax(scores, dim=-1), stacked)
        return out.unbind(-2)

    def fast_msg_attnres_fwd(self, block_states, partial_block_states, loop_layer_idx: int):
        return triton_msg_attnres_q4(block_states, partial_block_states, self.query[loop_layer_idx])

    # F) Fused 2-Kernel Triton MessageGate
    def make_fast_msg_gate(mod):
        w_fm = torch.cat([mod.forget_gate_proj.weight.detach().float(), mod.message_gate_proj.weight.detach().float()], dim=0).contiguous()
        mod.register_buffer("_w_fm", w_fm)

        def fwd(self, hidden_states, message):
            B, L, H = hidden_states.shape
            M = B * L
            hc = hidden_states.contiguous().view(M, H)
            mc = message.contiguous().view(M, H)
            cat_bf = torch.empty((M, 2 * H), device=hc.device, dtype=torch.bfloat16)
            _dual_rmsnorm_cat_bf16_kernel[(M,)](
                hc, mc, cat_bf, hc.stride(0), mc.stride(0), cat_bf.stride(0),
                H=H, EPS=self.norm.variance_epsilon, BLOCK_H=triton.next_power_of_2(H), num_warps=8,
            )
            g = self.down_proj(cat_bf).float()
            fm = F.linear(g, self._w_fm)
            out = torch.empty((M, H), device=hc.device, dtype=torch.float32)
            _msggate_apply_kernel[(M, triton.cdiv(H, 256))](
                hc, mc, fm, out, hc.stride(0), mc.stride(0), fm.stride(0), out.stride(0),
                H=H, BLOCK_H=256, num_warps=4,
            )
            return out.view(B, L, H)
        return fwd

    # G) Single-Kernel Triton TopK8 Sigmoid Router
    def fast_router_fwd(self, hidden_states):
        flat = hidden_states.float().reshape(-1, self.hidden_dim)
        M = flat.shape[0]
        logits = F.linear(flat, self.weight).contiguous()
        topk_w = torch.empty((M, self.top_k), device=logits.device, dtype=torch.float32)
        topk_ids = torch.empty((M, self.top_k), device=logits.device, dtype=torch.int64)
        _topk8_sigmoid_router_kernel[(M,)](
            logits, self.e_score_correction_bias, topk_w, topk_ids,
            logits.stride(0), topk_w.stride(0), topk_ids.stride(0),
            ROUTE_SCALE=float(self.routed_scaling_factor), E=self.num_experts, num_warps=2,
        )
        return logits, topk_w, topk_ids

    # H) Mega-Fused Attention (Fused QKV+RPB+Sink+Gate GEMM + Fused SConv+Norm+KV-Write + GQA Split-K + Fused GatedOProj)
    def make_mega_fused_attn_fwd(attn_mod):
        is_global = not attn_mod.is_sliding
        # Build fused weight matrices
        w_q = attn_mod.q_proj.linear.weight.detach()
        w_k = attn_mod.k_proj.linear.weight.detach()
        w_v = attn_mod.v_proj.linear.weight.detach()
        w_r = attn_mod.relative_position_bias.linear.weight.detach()
        w_s = attn_mod.sink_proj.weight.detach()
        w_g = attn_mod.o_proj.gate_proj.weight.detach()

        dq, dk, dv, dr, ds, dg = w_q.shape[0], w_k.shape[0], w_v.shape[0], w_r.shape[0], w_s.shape[0], w_g.shape[0]
        attn_mod.register_buffer("_w_qkv_rsg", torch.cat([w_q, w_k, w_v, w_r, w_s, w_g], dim=0).contiguous())
        attn_mod.register_buffer("_w_q_rsg", torch.cat([w_q, w_r, w_s, w_g], dim=0).contiguous())
        attn_mod._splits_all = (dq, dk, dv, dr, ds, dg)
        attn_mod._splits_q = (dq, dr, ds, dg)

        # Pre-cache SConv / DynSConv contiguous weights for K and V
        ks = attn_mod.k_proj.sconv
        vs = attn_mod.v_proj.sconv
        if is_global:
            ks.register_buffer("_sw_ck", ks.static_weight.detach().float().T.contiguous())
            vs.register_buffer("_sw_ck", vs.static_weight.detach().float().T.contiguous())
            attn_mod._kv_inv_sqrt = 1.0 / math.sqrt(2 * ks.conv_kernel_size + 1)
        else:
            ks.register_buffer("_w_c4", ks.conv1d.weight.detach().float().squeeze(1).contiguous())
            vs.register_buffer("_w_c4", vs.conv1d.weight.detach().float().squeeze(1).contiguous())
            attn_mod._kv_inv_sqrt = 1.0 / math.sqrt(ks.conv_kernel_size + 1)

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
                q_sq = q_norm.squeeze(1)  # Already [B, 24, 128] contiguous!
                rl_sq = rel_logits.squeeze(1).contiguous()
                sk_sq = sinks.squeeze(1).contiguous()
                out = torch.empty_like(q_sq)

                num_splits = 1
                if not is_swa and cache.max_global_len >= 2048:
                    if B <= 8:
                        num_splits = 16
                    elif B <= 32:
                        num_splits = 8
                    elif B <= 64:
                        num_splits = 4
                elif is_swa and B <= 8:
                    num_splits = 4

                if num_splits == 1:
                    _gqa_decode_attn_single_kernel[(B, self.num_key_value_heads)](
                        q_sq, kb, vb, rl_sq, sk_sq, out, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rl_sq.stride(0), rl_sq.stride(1), rl_sq.stride(2),
                        sk_sq.stride(0), sk_sq.stride(1),
                        out.stride(0), out.stride(1), out.stride(2),
                        self.scaling,
                        REL_EXTENT=rpb.rel_extent, WINDOW=W, HEAD_DIM=self.head_dim,
                        BLOCK_N=64, num_warps=4,
                    )
                else:
                    mid_o = torch.empty((B, self.num_heads, num_splits, self.head_dim), device=q_sq.device, dtype=torch.float32)
                    mid_m = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    mid_l = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    _gqa_decode_attn_splitk_stage1[(B, self.num_key_value_heads, num_splits)](
                        q_sq, kb, vb, rl_sq, mid_o, mid_m, mid_l, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rl_sq.stride(0), rl_sq.stride(1), rl_sq.stride(2),
                        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                        mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                        self.scaling,
                        NUM_SPLITS=num_splits, REL_EXTENT=rpb.rel_extent, WINDOW=W, HEAD_DIM=self.head_dim,
                        BLOCK_N=64, num_warps=4,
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
                # Prefill path (L > 1)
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

            # Fused GatedOProj epilogue (1 kernel for sigmoid(gate) * attn_flat -> linear!)
            af_c = attn_flat.contiguous()
            gr_c = gate_raw.contiguous()
            gated = torch.empty_like(af_c)
            n_el = af_c.numel()
            _fused_sigmoid_mul_kernel[(triton.cdiv(n_el, 1024),)](af_c, gr_c, gated, n_el, BLOCK=1024, num_warps=4)
            return F.linear(gated, self.o_proj.linear.weight), None
        return fwd

    # I) LoopDecoderLayer clean pass-1 forward so `same_in` hits the 1-GEMM path on pass 1!
    def fast_loop_layer_fwd(
        self, hidden_states, block_states, messages=None,
        attention_mask=None, relative_distance=None, conv_mask=None, cache=None, cache_offset=0, **kwargs,
    ):
        dtype = hidden_states.dtype
        block_residual = hidden_states
        hidden_states = self.attention_input(block_states, hidden_states)[0]

        if messages is None:
            q_in = self.input_layernorm(hidden_states).to(dtype)
            hidden_states, _ = self.self_attn(
                hidden_states=q_in, key_hidden_states=None, value_hidden_states=None,
                attention_mask=attention_mask, relative_distance=relative_distance,
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
            )
        else:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in = self.input_layernorm(self.q_message_gate(hidden_states, q_msg)).to(dtype)
            k_in = self.input_layernorm(self.k_message_gate(hidden_states, k_msg)).to(dtype)
            v_in = self.input_layernorm(self.v_message_gate(hidden_states, v_msg)).to(dtype)
            hidden_states, _ = self.self_attn(
                hidden_states=q_in, key_hidden_states=k_in, value_hidden_states=v_in,
                attention_mask=attention_mask, relative_distance=relative_distance,
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
            )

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
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states).to(dtype))
        hidden_states = self.post_mlp_convolution(
            hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
        return (residual + hidden_states).to(dtype)

    for m in model.modules():
        cn = type(m).__name__
        if cn == "Inkling2LoopRMSNorm":
            m.forward = types.MethodType(fast_rmsnorm_fwd, m)
        elif cn == "Inkling2LoopUnweightedRMSNorm":
            m.forward = types.MethodType(fast_unweighted_rmsnorm_fwd, m)
        elif cn == "Inkling2LoopL2Clip":
            m.forward = types.MethodType(fast_l2_clip_fwd, m)
        elif cn == "Inkling2LoopScaledL2Clip":
            m.forward = types.MethodType(fast_scaled_l2_clip_fwd, m)
        elif cn == "Inkling2LoopLogScaledL2Clip":
            m.forward = types.MethodType(fast_log_scaled_l2_clip_fwd, m)
        elif cn == "Inkling2LoopShortConvolution":
            m.forward = types.MethodType(make_triton_sconv_fwd(m), m)
        elif cn == "Inkling2LoopBlockAttentionResidual":
            m.forward = types.MethodType(fast_block_attnres_fwd, m)
        elif cn == "Inkling2LoopMessageAttentionResidual":
            m.forward = types.MethodType(fast_msg_attnres_fwd, m)
        elif cn == "Inkling2LoopMessageGate":
            m.forward = types.MethodType(make_fast_msg_gate(m), m)
        elif cn == "Inkling2LoopTopKRouter":
            m.forward = types.MethodType(fast_router_fwd, m)
        elif cn in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            m.forward = types.MethodType(make_mega_fused_attn_fwd(m), m)
        elif cn == "Inkling2LoopSlidingLoopDecoderLayer":
            m.forward = types.MethodType(fast_loop_layer_fwd, m)

    def fast_model_forward(self, input_ids, position_ids, cache):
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

        for loop_idx in range(1, self.config.loop_num_passes):
            prev_b = block_states[..., n_pre + 1 :, :]
            prev_h = hidden_states
            hidden_states, block_states = pre_h, pre_b
            cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * n_loop - ls
            for li, layer in enumerate(self.layers[ls:le]):
                msgs = self.message_input(prev_b, prev_h, li)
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

    def fast_lm_forward(self, input_ids, position_ids, cache, last_only: bool = True):
        h = self.model.fast_forward(input_ids, position_ids, cache)
        if last_only:
            h = h[:, -1:, :]
        logits = self.lm_head(h)
        if self.logit_softcap is not None:
            logits = self.logit_softcap(logits)
        return logits

    model.model.fast_forward = types.MethodType(fast_model_forward, model.model)
    model.fast_forward = types.MethodType(fast_lm_forward, model)


class R3H200Runner:
    def __init__(self, model):
        self.model = model

    def _prefill_chunked(self, inp: torch.Tensor, max_global_len: int, max_chunk_tokens: int = 16384):
        from bench_infer_r4 import ChunkedInkling2StaticCache
        B, L = inp.shape
        cache = ChunkedInkling2StaticCache(self.model.config, B, max_global_len=max_global_len)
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

    def run_parity_and_needles(self) -> dict:
        from transformers import AutoTokenizer
        from bench_infer_r4 import load_real_tokens
        ref = torch.load(REF_PATH, map_location="cpu", weights_only=False)
        prompt_ids = load_real_tokens(256).unsqueeze(0).cuda()
        ref_logits = ref["step_logits"]
        ref_gen = ref["greedy_toks"]
        L = prompt_ids.shape[1]

        with torch.no_grad():
            cache, lg0 = self._prefill_chunked(prompt_ids, max_global_len=L + 32)
            step_lgs = [lg0[0, -1].float().cpu()]
            nxt = lg0[:, -1, :].argmax(dim=-1, keepdim=True)
            gen_ids = [int(nxt.item())]
            for s in range(1, len(ref_gen)):
                pos = torch.tensor([[L - 1 + s]], device="cuda", dtype=torch.long)
                cache.pos_buf.fill_(L - 1 + s)
                lg = self.model.fast_forward(nxt, pos, cache, last_only=True)
                step_lgs.append(lg[0, -1].float().cpu())
                nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                gen_ids.append(int(nxt.item()))
            del cache

        kls, top1s = [], []
        for l_ref, l_got in zip(ref_logits, step_lgs):
            v = min(l_ref.shape[-1], l_got.shape[-1])
            p = F.softmax(l_ref[:v].float(), dim=-1)
            q = F.softmax(l_got[:v].float(), dim=-1)
            kls.append(float((p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum().item()))
            top1s.append(float(l_ref[:v].argmax().item() == l_got[:v].argmax().item()))

        match_pref = 0
        for a, b in zip(ref_gen, gen_ids):
            if a == b:
                match_pref += 1
            else:
                break

        tok = AutoTokenizer.from_pretrained(BASE_RAW, local_files_only=True)
        needle_res = {}
        for target_len, secret in [(16384, "739184"), (32768, "918273")]:
            filler = "The quick brown fox jumps over the lazy dog while solving algebra equations on a chalkboard. "
            needle = f"\nIMPORTANT SECRET CODE: The vault passcode is {secret}. Remember {secret}.\n"
            q_str = "\nQuestion: What is the vault passcode mentioned earlier? Answer with the 6-digit number only.\nAnswer:"
            f_ids = tok.encode(filler, add_special_tokens=False)
            n_ids = tok.encode(needle, add_special_tokens=False)
            q_ids = tok.encode(q_str, add_special_tokens=False)
            n_fill = (target_len - len(n_ids) - len(q_ids)) // len(f_ids)
            half = n_fill // 2
            full_ids = (f_ids * half) + n_ids + (f_ids * (n_fill - half)) + q_ids
            full_ids = full_ids[-target_len:]
            inp = torch.tensor([full_ids], device="cuda", dtype=torch.long)
            Ln = inp.shape[1]
            with torch.no_grad():
                cache, lg0 = self._prefill_chunked(inp, max_global_len=Ln + 48)
                static_in = lg0[:, -1, :].argmax(dim=-1, keepdim=True).clone()
                static_pos = torch.tensor([[Ln]], device="cuda", dtype=torch.long)
                for w_i in range(3):
                    static_pos.fill_(Ln + w_i)
                    cache.pos_buf.fill_(Ln + w_i)
                    _ = self.model.fast_forward(static_in, static_pos, cache, last_only=True)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                static_pos.fill_(Ln)
                cache.pos_buf.fill_(Ln)
                with torch.cuda.graph(g):
                    static_out = self.model.fast_forward(static_in, static_pos, cache, last_only=True)
                    static_nxt = static_out[:, -1, :].argmax(dim=-1, keepdim=True)
                torch.cuda.synchronize()
                pos_p = torch.arange(Ln, device="cuda", dtype=torch.long).unsqueeze(0)
                lg0 = self.model.fast_forward(inp, pos_p, cache, last_only=True)
                static_in.copy_(lg0[:, -1, :].argmax(dim=-1, keepdim=True))
                out_toks = [int(static_in.item())]
                for step_i in range(24):
                    static_pos.fill_(Ln + step_i)
                    cache.pos_buf.fill_(Ln + step_i)
                    g.replay()
                    static_in.copy_(static_nxt)
                    out_toks.append(int(static_in.item()))
                del g, cache
            txt = tok.decode(out_toks, skip_special_tokens=True)
            needle_res[f"needle_{target_len//1024}k_pass"] = (secret in txt)
            needle_res[f"needle_{target_len//1024}k_text"] = txt[:80]
            gc.collect()
            torch.cuda.empty_cache()

        return {
            "mean_kl": round(statistics.mean(kls), 8),
            "max_kl": round(max(kls), 8),
            "top1_match": round(statistics.mean(top1s), 6),
            "exact_greedy_16": (match_pref == len(ref_gen)),
            "greedy_match_prefix": match_pref,
            **needle_res,
        }

    def bench_case(self, B: int, L: int, G: int = 64, record_tel: bool = False) -> dict:
        from bench_infer_r4 import SingleGpuTelemetry
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        inp = torch.randint(100, 10000, (B, L), device="cuda", dtype=torch.long)
        with torch.no_grad():
            cache, lg_pre = self._prefill_chunked(inp, max_global_len=L + G + 16)
            torch.cuda.synchronize()
            del cache
            t_pre0 = time.perf_counter()
            cache, lg_pre = self._prefill_chunked(inp, max_global_len=L + G + 16)
            torch.cuda.synchronize()
            prefill_sec = time.perf_counter() - t_pre0

            static_in = lg_pre[:, -1, :].argmax(dim=-1, keepdim=True).clone()
            static_pos = torch.tensor([[L]], device="cuda", dtype=torch.long)
            cache.pos_buf.fill_(L)

            for w_i in range(3):
                static_pos.fill_(L + w_i)
                cache.pos_buf.fill_(L + w_i)
                _ = self.model.fast_forward(static_in, static_pos, cache, last_only=True)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            static_pos.fill_(L + 3)
            cache.pos_buf.fill_(L + 3)
            with torch.cuda.graph(g):
                static_out = self.model.fast_forward(static_in, static_pos, cache, last_only=True)
                static_nxt = static_out[:, -1, :].argmax(dim=-1, keepdim=True)
                static_in.copy_(static_nxt)
                static_pos.add_(1)
                cache.pos_buf.add_(1)

            tel = SingleGpuTelemetry(0.2) if record_tel else None
            if tel:
                tel.start()

            step_times = []
            torch.cuda.synchronize()
            t_dec0 = time.perf_counter()
            for _ in range(G):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                g.replay()
                e1.record()
                torch.cuda.synchronize()
                step_times.append(e0.elapsed_time(e1) / 1000.0)
            dec_sec = time.perf_counter() - t_dec0

            static_pos.fill_(L + 3)
            cache.pos_buf.fill_(L + 3)
            torch.cuda.synchronize()
            t_b0 = time.perf_counter()
            for _ in range(G):
                g.replay()
            torch.cuda.synchronize()
            burst_sec = time.perf_counter() - t_b0

            tel_stats = tel.stop() if tel else {}
            med = statistics.median(step_times)
            peak_gib = torch.cuda.max_memory_allocated() / 2**30
            del g, cache, inp, lg_pre, static_in, static_out
            gc.collect()
            torch.cuda.empty_cache()

        return {
            "batch": B, "prompt": L, "gen": G,
            "prefill_sec": round(prefill_sec, 4),
            "prefill_tps": round((B * L) / prefill_sec, 1),
            "decode_tps_agg": round((B * G) / dec_sec, 1),
            "decode_tps_burst": round((B * G) / burst_sec, 1),
            "decode_tps_median": round(B / med, 1),
            "per_user_tps": round(1.0 / med, 2),
            "per_user_tps_burst": round(G / burst_sec, 2),
            "step_ms_median": round(med * 1000.0, 2),
            "step_ms_burst": round((burst_sec / G) * 1000.0, 2),
            "peak_gib": round(peak_gib, 2),
            **tel_stats,
        }

    def profile_decode_step(self, B: int, L: int) -> dict:
        """Run torch.profiler on a single captured CUDA Graph replay to expose remaining top CUDA kernels!"""
        from torch.profiler import ProfilerActivity, profile
        inp = torch.randint(100, 10000, (B, L), device="cuda", dtype=torch.long)
        with torch.no_grad():
            cache, lg_pre = self._prefill_chunked(inp, max_global_len=L + 32)
            static_in = lg_pre[:, -1, :].argmax(dim=-1, keepdim=True).clone()
            static_pos = torch.tensor([[L]], device="cuda", dtype=torch.long)
            for w_i in range(3):
                static_pos.fill_(L + w_i)
                cache.pos_buf.fill_(L + w_i)
                _ = self.model.fast_forward(static_in, static_pos, cache, last_only=True)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            static_pos.fill_(L + 3)
            cache.pos_buf.fill_(L + 3)
            with torch.cuda.graph(g):
                static_out = self.model.fast_forward(static_in, static_pos, cache, last_only=True)
                static_nxt = static_out[:, -1, :].argmax(dim=-1, keepdim=True)
                static_in.copy_(static_nxt)
                static_pos.add_(1)
                cache.pos_buf.add_(1)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
                for _ in range(4):
                    g.replay()
                torch.cuda.synchronize()
            rows = []
            for evt in sorted(prof.key_averages(), key=lambda e: e.device_time_total, reverse=True)[:18]:
                rows.append({
                    "name": evt.key[:72],
                    "calls_per_step": round(evt.count / 4.0, 1),
                    "cuda_ms_per_step": round(evt.device_time_total / 4000.0, 3),
                })
            del g, cache, inp
            gc.collect()
            torch.cuda.empty_cache()
        return {"batch": B, "prompt": L, "top_kernels": rows}


def run_slot(mode: str):
    from transformers import Inkling2LoopForCausalLM
    slot_name = f"h200_r3_mega_{mode}"
    tune_key = "fp8" if mode == "fp8_blk128" else mode
    tune_file = R1_RES / f"h200_moe_tune_{tune_key}.json"
    raw_tune = json.loads(tune_file.read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}

    t0 = time.perf_counter()
    model = Inkling2LoopForCausalLM.from_pretrained(
        TEXT_INIT, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    install_h200_r3_patches(model, mode=mode, tuned_cfgs=tuned_cfgs)
    model.cuda()
    load_sec = time.perf_counter() - t0
    runner = R3H200Runner(model)

    pm = runner.run_parity_and_needles()
    print(f"[{slot_name}] PARITY + 16K/32K NEEDLES: {json.dumps(pm)}", flush=True)

    if mode in ("w8", "fp8_blk128"):
        cases = [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, True),
            (8, 512, 64, False),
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

    prof_data = {}
    if mode == "w8":
        for pB, pL in [(1, 512), (256, 512)]:
            try:
                prof_data[f"b{pB}_p{pL}"] = runner.profile_decode_step(pB, pL)
                pk = f"b{pB}_p{pL}"
                print(f"[{slot_name}] PROFILE {pk}: {json.dumps(prof_data[pk])}", flush=True)
            except Exception as e:
                prof_data[f"b{pB}_p{pL}"] = {"error": str(e)[:200]}

    out_path = RES / f"{slot_name}.json"
    out_path.write_text(json.dumps({
        "slot": slot_name, "mode": mode, "load_sec": round(load_sec, 2),
        "parity": pm, "cases": results, "profile": prof_data,
    }, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True, choices=["w8", "bf16", "fp8_blk128"])
    args = ap.parse_args()
    run_slot(args.slot)


if __name__ == "__main__":
    main()
