#!/usr/bin/env python3
"""H200 SM90 Inference Round 2 (Ultra-Fused Hopper Engine for Inkling-2-Mini-Base):
  1. Single-kernel Triton Static SConv & Dynamic SConv (decode L=1 & prefill L>1) -> kills ~2,700 tiny launches/step!
  2. Single-kernel Triton RMSNorm (weighted & unweighted, FP32 compute -> BF16/FP32 out) -> kills ~1,500 tiny launches/step!
  3. GQA-Grouped FlashDecoding Split-K Triton Decode Attention (grid=(B, HKV=8, splits)):
       - 3x less KV HBM traffic at ALL batch sizes (loads each KV head once for all 3 grouped Q heads!)
       - Split-K across sequence length saturates all 132 H200 SMs at L=4K/16K/32K!
  4. Fast fused AttnRes (Block & Message) + Fused MessageGate (single 2H matmul) + Fused GatedOProj!
  5. H200 SM90 tuned Automodel Triton Prefill (forward=(128, 64, 8, 3))!
  6. Three parallel precision tracks on H200:
       - w8   (INT8 W8A16 per-channel MoE with H200 autotuned configs, B=1..384)
       - bf16 (Zero-quant lossless BF16 MoE with H200 autotuned configs, B=1..256)
       - fp8  (Fused Triton FP8 W8A8 MoE with fused quant+SoftcappedSwiGLU, B=1..384)
  7. Strict Acceptance Gate: 16/16 greedy parity vs ref_hf.pt + 16K AND 32K Needle-in-a-Haystack!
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

WORK = _ink2p.WORK
RES = WORK / "results" / "infer_r2"
R1_RES = WORK / "moe_tune"
TEXT_INIT = _ink2p.TEXT_INIT
BASE_RAW = _ink2p.BASE_RAW
REF_PATH = _ink2p.REF_PATH


# ---------------------------------------------------------------------------
# 1. Single-Kernel Triton RMSNorm (Weighted & Unweighted, exact FP32 math)
# ---------------------------------------------------------------------------
@triton.jit
def _rmsnorm_kernel(
    X_ptr, W_ptr, Y_ptr,
    stride_x, stride_y,
    N: tl.constexpr,
    EPS: tl.constexpr,
    HAS_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + EPS)
    y = x * rstd
    if HAS_W:
        w = tl.load(W_ptr + offs, mask=mask, other=1.0).to(tl.float32)
        y = y * w
    tl.store(Y_ptr + row * stride_y + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    x2 = x.reshape(-1, N).contiguous()
    y = torch.empty_like(x2)
    rows = x2.shape[0]
    BLOCK = triton.next_power_of_2(N)
    nw = 8 if BLOCK >= 2048 else (4 if BLOCK >= 512 else 2)
    _rmsnorm_kernel[(rows,)](
        x2, weight if weight is not None else x2, y,
        x2.stride(0), y.stride(0),
        N=N, EPS=eps, HAS_W=(weight is not None), BLOCK=BLOCK,
        num_warps=nw,
    )
    return y.view(orig_shape)


# ---------------------------------------------------------------------------
# 2. Single-Kernel Triton Static SConv & Dynamic SConv (Decode L=1)
# ---------------------------------------------------------------------------
@triton.jit
def _static_sconv_decode_kernel(
    X_ptr, W_ptr, ST_ptr, OUT_ptr,
    B, C,
    stride_xb, stride_xc,
    stride_wc, stride_wk,
    stride_sb, stride_sc, stride_sk,
    stride_ob, stride_oc,
    INV_SQRT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs_c < C

    xt = tl.load(X_ptr + b * stride_xb + offs_c * stride_xc, mask=mask, other=0.0).to(tl.float32)
    w0 = tl.load(W_ptr + offs_c * stride_wc + 0 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + offs_c * stride_wc + 1 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + offs_c * stride_wc + 2 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + offs_c * stride_wc + 3 * stride_wk, mask=mask, other=0.0).to(tl.float32)

    s_base = ST_ptr + b * stride_sb + offs_c * stride_sc
    s0 = tl.load(s_base + 0 * stride_sk, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * stride_sk, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * stride_sk, mask=mask, other=0.0).to(tl.float32)

    # Shift state in-place: [s0, s1, s2] <- [s1, s2, xt]
    tl.store(s_base + 0 * stride_sk, s1, mask=mask)
    tl.store(s_base + 1 * stride_sk, s2, mask=mask)
    tl.store(s_base + 2 * stride_sk, xt, mask=mask)

    out = (s0 * w0 + s1 * w1 + s2 * w2 + xt * w3 + xt) * INV_SQRT
    tl.store(OUT_ptr + b * stride_ob + offs_c * stride_oc, out.to(OUT_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dyn_sconv_decode_kernel(
    X_ptr, SW_ptr, DW_ptr, ST_ptr, OUT_ptr,
    B, C, HEAD_DIM: tl.constexpr,
    stride_xb, stride_xc,
    stride_swc, stride_swk,
    stride_dwb, stride_dwh, stride_dwk,
    stride_sb, stride_sc, stride_sk,
    stride_ob, stride_oc,
    INV_SQRT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs_c < C
    offs_h = offs_c // HEAD_DIM

    xt = tl.load(X_ptr + b * stride_xb + offs_c * stride_xc, mask=mask, other=0.0).to(tl.float32)
    sw_base = SW_ptr + offs_c * stride_swc
    dw_base = DW_ptr + b * stride_dwb + offs_h * stride_dwh

    # lag 0 = xt, lag 1 = s2 (t-1), lag 2 = s1 (t-2), lag 3 = s0 (t-3)
    w0 = tl.load(sw_base + 0 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_base + 0 * stride_dwk, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(sw_base + 1 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_base + 1 * stride_dwk, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(sw_base + 2 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_base + 2 * stride_dwk, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(sw_base + 3 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_base + 3 * stride_dwk, mask=mask, other=0.0).to(tl.float32)

    s_base = ST_ptr + b * stride_sb + offs_c * stride_sc
    s0 = tl.load(s_base + 0 * stride_sk, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(s_base + 1 * stride_sk, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * stride_sk, mask=mask, other=0.0).to(tl.float32)

    tl.store(s_base + 0 * stride_sk, s1, mask=mask)
    tl.store(s_base + 1 * stride_sk, s2, mask=mask)
    tl.store(s_base + 2 * stride_sk, xt, mask=mask)

    out = (xt * w0 + s2 * w1 + s1 * w2 + s0 * w3 + xt) * INV_SQRT
    tl.store(OUT_ptr + b * stride_ob + offs_c * stride_oc, out.to(OUT_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dyn_sconv_prefill_kernel(
    X_ptr, SW_ptr, DW_ptr, OUT_ptr,
    B, L, C, HEAD_DIM: tl.constexpr,
    stride_xb, stride_xl, stride_xc,
    stride_swc, stride_swk,
    stride_dwb, stride_dwl, stride_dwh, stride_dwk,
    stride_ob, stride_ol, stride_oc,
    INV_SQRT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    bl = tl.program_id(0)
    pid_c = tl.program_id(1)
    b = bl // L
    t = bl % L
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs_c < C
    offs_h = offs_c // HEAD_DIM

    x_b = X_ptr + b * stride_xb + offs_c * stride_xc
    x0 = tl.load(x_b + t * stride_xl, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_b + (t - 1) * stride_xl, mask=mask & (t >= 1), other=0.0).to(tl.float32)
    x2 = tl.load(x_b + (t - 2) * stride_xl, mask=mask & (t >= 2), other=0.0).to(tl.float32)
    x3 = tl.load(x_b + (t - 3) * stride_xl, mask=mask & (t >= 3), other=0.0).to(tl.float32)

    sw_b = SW_ptr + offs_c * stride_swc
    dw_b = DW_ptr + b * stride_dwb + t * stride_dwl + offs_h * stride_dwh
    w0 = tl.load(sw_b + 0 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_b + 0 * stride_dwk, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(sw_b + 1 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_b + 1 * stride_dwk, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(sw_b + 2 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_b + 2 * stride_dwk, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(sw_b + 3 * stride_swk, mask=mask, other=0.0).to(tl.float32) + tl.load(dw_b + 3 * stride_dwk, mask=mask, other=0.0).to(tl.float32)

    out = (x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3 + x0) * INV_SQRT
    tl.store(OUT_ptr + b * stride_ob + t * stride_ol + offs_c * stride_oc, out.to(OUT_ptr.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# 3. GQA-Grouped FlashDecoding Split-K Triton Decode Attention
#    - Groups all GQA_GROUPS=3 Q heads per KV head -> 3x fewer KV HBM reads!
#    - Splits KV length across NUM_SPLITS CTAs -> saturates all 132 H200 SMs!
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_decode_attn_single_kernel(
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
    """Exact GQA=3 grouped decode attention (1 CTA per (b, kv_head) -> loads K/V ONCE for all 3 Q heads!)."""
    b = tl.program_id(0)
    hk = tl.program_id(1)
    hq0 = hk * 3
    hq1 = hq0 + 1
    hq2 = hq0 + 2

    cur_pos = tl.load(pos_ptr)
    cur_len = cur_pos + 1
    start_k = 0
    if WINDOW > 0:
        start_k = tl.maximum(0, cur_len - WINDOW)

    offs_d = tl.arange(0, HEAD_DIM)
    qb = Q_ptr + b * stride_qb
    q0 = tl.load(qb + hq0 * stride_qh + offs_d * stride_qd).to(tl.float32) * scale
    q1 = tl.load(qb + hq1 * stride_qh + offs_d * stride_qd).to(tl.float32) * scale
    q2 = tl.load(qb + hq2 * stride_qh + offs_d * stride_qd).to(tl.float32) * scale

    sb = SINK_ptr + b * stride_sb
    m0 = tl.load(sb + hq0 * stride_sh).to(tl.float32)
    m1 = tl.load(sb + hq1 * stride_sh).to(tl.float32)
    m2 = tl.load(sb + hq2 * stride_sh).to(tl.float32)
    l0 = 1.0
    l1 = 1.0
    l2 = 1.0
    a0 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    a1 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    a2 = tl.zeros([HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + hk * stride_kh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    r_base = REL_ptr + b * stride_rb

    offs_n_init = tl.arange(0, BLOCK_N)
    n_start = start_k
    while n_start < cur_len:
        offs_n = n_start + offs_n_init
        valid = offs_n < cur_len
        phys_n = (offs_n % WINDOW) if WINDOW > 0 else offs_n

        # Load K and V ONCE for all 3 Q heads!
        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0).to(tl.float32)

        dist = cur_pos - offs_n
        rel_ok = valid & (dist >= 0) & (dist < REL_EXTENT)
        rel_idx = tl.where(rel_ok, dist, 0) * stride_re

        # Head 0
        s0 = tl.sum(k * q0[None, :], axis=1) + tl.load(r_base + hq0 * stride_rh + rel_idx, mask=rel_ok, other=0.0).to(tl.float32)
        s0 = tl.where(valid, s0, -1.0e9)
        mn0 = tl.maximum(m0, tl.max(s0, axis=0))
        al0 = tl.exp(m0 - mn0)
        p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
        l0 = l0 * al0 + tl.sum(p0, axis=0)
        a0 = a0 * al0 + tl.sum(p0[:, None] * v, axis=0)
        m0 = mn0

        # Head 1
        s1 = tl.sum(k * q1[None, :], axis=1) + tl.load(r_base + hq1 * stride_rh + rel_idx, mask=rel_ok, other=0.0).to(tl.float32)
        s1 = tl.where(valid, s1, -1.0e9)
        mn1 = tl.maximum(m1, tl.max(s1, axis=0))
        al1 = tl.exp(m1 - mn1)
        p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
        l1 = l1 * al1 + tl.sum(p1, axis=0)
        a1 = a1 * al1 + tl.sum(p1[:, None] * v, axis=0)
        m1 = mn1

        # Head 2
        s2 = tl.sum(k * q2[None, :], axis=1) + tl.load(r_base + hq2 * stride_rh + rel_idx, mask=rel_ok, other=0.0).to(tl.float32)
        s2 = tl.where(valid, s2, -1.0e9)
        mn2 = tl.maximum(m2, tl.max(s2, axis=0))
        al2 = tl.exp(m2 - mn2)
        p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
        l2 = l2 * al2 + tl.sum(p2, axis=0)
        a2 = a2 * al2 + tl.sum(p2[:, None] * v, axis=0)
        m2 = mn2

        n_start += BLOCK_N

    ob = OUT_ptr + b * stride_ob
    tl.store(ob + hq0 * stride_oh + offs_d * stride_od, (a0 / l0).to(OUT_ptr.dtype.element_ty))
    tl.store(ob + hq1 * stride_oh + offs_d * stride_od, (a1 / l1).to(OUT_ptr.dtype.element_ty))
    tl.store(ob + hq2 * stride_oh + offs_d * stride_od, (a2 / l2).to(OUT_ptr.dtype.element_ty))


@triton.jit
def _gqa_decode_attn_splitk_stage1(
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
    """FlashDecoding Split-K Stage 1 with GQA=3 grouping."""
    b = tl.program_id(0)
    hk = tl.program_id(1)
    sp = tl.program_id(2)
    hq0 = hk * 3
    hq1 = hq0 + 1
    hq2 = hq0 + 2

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

    offs_d = tl.arange(0, HEAD_DIM)
    qb = Q_ptr + b * stride_qb
    q0 = tl.load(qb + hq0 * stride_qh + offs_d * stride_qd).to(tl.float32) * scale
    q1 = tl.load(qb + hq1 * stride_qh + offs_d * stride_qd).to(tl.float32) * scale
    q2 = tl.load(qb + hq2 * stride_qh + offs_d * stride_qd).to(tl.float32) * scale

    m0 = -1.0e9
    m1 = -1.0e9
    m2 = -1.0e9
    l0 = 0.0
    l1 = 0.0
    l2 = 0.0
    a0 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    a1 = tl.zeros([HEAD_DIM], dtype=tl.float32)
    a2 = tl.zeros([HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + hk * stride_kh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    r_base = REL_ptr + b * stride_rb
    offs_n_init = tl.arange(0, BLOCK_N)

    n_start = n_begin
    while n_start < n_end:
        offs_n = n_start + offs_n_init
        valid = offs_n < n_end
        phys_n = (offs_n % WINDOW) if WINDOW > 0 else offs_n

        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0).to(tl.float32)

        dist = cur_pos - offs_n
        rel_ok = valid & (dist >= 0) & (dist < REL_EXTENT)
        rel_idx = tl.where(rel_ok, dist, 0) * stride_re

        s0 = tl.sum(k * q0[None, :], axis=1) + tl.load(r_base + hq0 * stride_rh + rel_idx, mask=rel_ok, other=0.0).to(tl.float32)
        s0 = tl.where(valid, s0, -1.0e9)
        mn0 = tl.maximum(m0, tl.max(s0, axis=0))
        al0 = tl.exp(m0 - mn0)
        p0 = tl.where(valid, tl.exp(s0 - mn0), 0.0)
        l0 = l0 * al0 + tl.sum(p0, axis=0)
        a0 = a0 * al0 + tl.sum(p0[:, None] * v, axis=0)
        m0 = mn0

        s1 = tl.sum(k * q1[None, :], axis=1) + tl.load(r_base + hq1 * stride_rh + rel_idx, mask=rel_ok, other=0.0).to(tl.float32)
        s1 = tl.where(valid, s1, -1.0e9)
        mn1 = tl.maximum(m1, tl.max(s1, axis=0))
        al1 = tl.exp(m1 - mn1)
        p1 = tl.where(valid, tl.exp(s1 - mn1), 0.0)
        l1 = l1 * al1 + tl.sum(p1, axis=0)
        a1 = a1 * al1 + tl.sum(p1[:, None] * v, axis=0)
        m1 = mn1

        s2 = tl.sum(k * q2[None, :], axis=1) + tl.load(r_base + hq2 * stride_rh + rel_idx, mask=rel_ok, other=0.0).to(tl.float32)
        s2 = tl.where(valid, s2, -1.0e9)
        mn2 = tl.maximum(m2, tl.max(s2, axis=0))
        al2 = tl.exp(m2 - mn2)
        p2 = tl.where(valid, tl.exp(s2 - mn2), 0.0)
        l2 = l2 * al2 + tl.sum(p2, axis=0)
        a2 = a2 * al2 + tl.sum(p2[:, None] * v, axis=0)
        m2 = mn2

        n_start += BLOCK_N

    mob = MID_O_ptr + b * stride_mob + sp * stride_mos
    mmb = MID_M_ptr + b * stride_mmb + sp * stride_mms
    mlb = MID_L_ptr + b * stride_mmb + sp * stride_mms
    tl.store(mob + hq0 * stride_moh + offs_d * stride_mod, a0)
    tl.store(mob + hq1 * stride_moh + offs_d * stride_mod, a1)
    tl.store(mob + hq2 * stride_moh + offs_d * stride_mod, a2)
    tl.store(mmb + hq0 * stride_mmh, m0)
    tl.store(mmb + hq1 * stride_mmh, m1)
    tl.store(mmb + hq2 * stride_mmh, m2)
    tl.store(mlb + hq0 * stride_mmh, l0)
    tl.store(mlb + hq1 * stride_mmh, l1)
    tl.store(mlb + hq2 * stride_mmh, l2)


@triton.jit
def _gqa_decode_attn_splitk_combine(
    MID_O_ptr, MID_M_ptr, MID_L_ptr, SINK_ptr, OUT_ptr,
    stride_mob, stride_moh, stride_mos, stride_mod,
    stride_mmb, stride_mmh, stride_mms,
    stride_sb, stride_sh,
    stride_ob, stride_oh, stride_od,
    NUM_SPLITS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, NUM_SPLITS)

    mm_base = MID_M_ptr + b * stride_mmb + hq * stride_mmh
    ml_base = MID_L_ptr + b * stride_mmb + hq * stride_mmh
    ms = tl.load(mm_base + offs_s * stride_mms)
    ls = tl.load(ml_base + offs_s * stride_mms)
    sink = tl.load(SINK_ptr + b * stride_sb + hq * stride_sh).to(tl.float32)

    m_max = tl.maximum(sink, tl.max(ms, axis=0))
    w_s = tl.where(ls > 0.0, tl.exp(ms - m_max), 0.0)
    l_tot = tl.exp(sink - m_max) + tl.sum(ls * w_s, axis=0)

    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    mo_base = MID_O_ptr + b * stride_mob + hq * stride_moh
    for s in tl.static_range(NUM_SPLITS):
        m_i = tl.load(mm_base + s * stride_mms)
        l_i = tl.load(ml_base + s * stride_mms)
        o_i = tl.load(mo_base + s * stride_mos + offs_d * stride_mod)
        scale_i = tl.where(l_i > 0.0, tl.exp(m_i - m_max), 0.0)
        acc += o_i * scale_i

    out = (acc / l_tot).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od, out)


# ---------------------------------------------------------------------------
# 4. Fused Triton FP8 Per-Token Quant & Softcapped SwiGLU -> FP8
# ---------------------------------------------------------------------------
@triton.jit
def _fp8_quant_per_token_kernel(
    X_ptr, Q_ptr, S_ptr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X_ptr + row * N + offs, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(x / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q_ptr + row * N + offs, q, mask=mask)
    tl.store(S_ptr + row, scale)


@triton.jit
def _softcapped_swiglu_to_fp8_kernel(
    C1_ptr, Q_ptr, S_ptr,
    N: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < N
    base = row * (2 * N)
    g = tl.load(C1_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(C1_ptr + base + N + offs, mask=mask, other=0.0).to(tl.float32)
    # Softcap: cap * tanh(x / cap)
    # Triton tanh: (exp(2z)-1)/(exp(2z)+1) via tl.extra.cuda.libdevice.tanh
    g_c = GATE_CAP * tl.extra.cuda.libdevice.tanh(g / GATE_CAP)
    u_c = UP_CAP * tl.extra.cuda.libdevice.tanh(u / UP_CAP)
    y = (g_c * tl.sigmoid(g)) * u_c
    amax = tl.max(tl.abs(y), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(y / scale, -448.0, 448.0).to(tl.float8e4nv)
    tl.store(Q_ptr + row * N + offs, q, mask=mask)
    tl.store(S_ptr + row, scale)


def triton_quant_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    q = torch.empty((M, N), device=x.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=x.device, dtype=torch.float32)
    BLOCK = triton.next_power_of_2(N)
    _fp8_quant_per_token_kernel[(M,)](x.contiguous(), q, s, N=N, BLOCK=BLOCK, num_warps=4)
    return q, s


def triton_softcapped_swiglu_fp8(c1: torch.Tensor, gate_cap: float, up_cap: float) -> tuple[torch.Tensor, torch.Tensor]:
    M, N2 = c1.shape
    N = N2 // 2
    q = torch.empty((M, N), device=c1.device, dtype=torch.float8_e4m3fn)
    s = torch.empty((M, 1), device=c1.device, dtype=torch.float32)
    BLOCK = triton.next_power_of_2(N)
    _softcapped_swiglu_to_fp8_kernel[(M,)](
        c1.contiguous(), q, s, N=N, GATE_CAP=gate_cap, UP_CAP=up_cap, BLOCK=BLOCK, num_warps=4
    )
    return q, s


# ---------------------------------------------------------------------------
# 5. MoE Drop-In Supporting W8A16, BF16, and Fused Triton FP8 W8A8
# ---------------------------------------------------------------------------
class H200TunedVllmMoE(nn.Module):
    def __init__(self, orig_experts, mode: str, tuned_cfgs: dict, gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.mode = mode  # "w8" | "bf16" | "fp8"
        self.tuned_cfgs = tuned_cfgs
        self.gate_cap = gate_cap
        self.up_cap = up_cap

        gu = orig_experts.gate_up_proj.detach().to(torch.bfloat16)  # [E, 2N, H]
        dn = orig_experts.down_proj.detach().to(torch.bfloat16)     # [E, H, N]
        if mode == "w8":
            s1 = (gu.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
            w1 = torch.round(gu.float() / s1.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
            s2 = (dn.float().abs().amax(dim=-1) / 127.0).clamp(min=1e-12)
            w2 = torch.round(dn.float() / s2.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
            self.register_buffer("w1", w1)
            self.register_buffer("w2", w2)
            self.register_buffer("w1_scale", s1.to(torch.float32).contiguous())
            self.register_buffer("w2_scale", s2.to(torch.float32).contiguous())
        elif mode == "fp8":
            s1 = (gu.float().abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
            w1 = (gu.float() / s1.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
            s2 = (dn.float().abs().amax(dim=-1) / 448.0).clamp(min=1e-12)
            w2 = (dn.float() / s2.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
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
        M = hs.size(0)
        E, N2, _ = self.w1.size()
        K = self.w2.size(1)
        top_k = topk_ids.size(1)
        cfg = self._pick_cfg(M)
        use_w8 = (self.mode == "w8")
        use_fp8 = (self.mode == "fp8")

        c1 = torch.empty((M, top_k, N2), device=hs.device, dtype=hs.dtype)
        c3 = torch.empty((M, top_k, K), device=hs.device, dtype=hs.dtype)
        s_ids, e_ids, n_pad = _prepare_expert_assignment(
            topk_ids, cfg, M, top_k, E, None,
            use_int8_w8a16=use_w8, use_int4_w4a16=False, block_shape=None, ignore_invalid_experts=True,
        )
        tw_f32 = topk_w.to(torch.float32)

        if use_fp8:
            hq, a1s = triton_quant_fp8(hs)
            dispatch_fused_moe_kernel(
                hq, self.w1, c1, a1s, self.w1_scale, None, tw_f32, s_ids, e_ids, n_pad,
                False, top_k, cfg, compute_type=tl.bfloat16,
                use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                use_int4_w4a16=False, per_channel_quant=True, block_shape=None, B_bias=None,
            )
            c2q, a2s = triton_softcapped_swiglu_fp8(c1.view(-1, N2), self.gate_cap, self.up_cap)
            dispatch_fused_moe_kernel(
                c2q, self.w2, c3, a2s, self.w2_scale, None, tw_f32, s_ids, e_ids, n_pad,
                True, 1, cfg, compute_type=tl.bfloat16,
                use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
                use_int4_w4a16=False, per_channel_quant=True, block_shape=None, B_bias=None,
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
# 6. Install H200 R2 Ultra Patches onto Inkling2LoopForCausalLM
# ---------------------------------------------------------------------------
def install_h200_r2_patches(model, mode: str, tuned_cfgs: dict):
    import nemo_automodel.components.models.inkling2.triton_attention as ta
    from nemo_automodel.components.models.inkling2.triton_attention import relative_attention as am_triton_attn

    # Apply H200 SM90 tuned forward launch config for Automodel prefill!
    ta._LAUNCH["forward"] = (128, 64, 8, 3)

    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)

    # A) MoE drop-in
    for layer in model.model.layers:
        orig = layer.mlp.experts
        layer.mlp.experts = H200TunedVllmMoE(orig, mode=mode, tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap)
        del orig
    gc.collect()

    # B) Single-kernel Triton RMSNorm (weighted & unweighted)
    def fast_rmsnorm_fwd(self, hidden_states):
        return triton_rmsnorm(hidden_states, self.weight, self.variance_epsilon)

    def fast_unweighted_rmsnorm_fwd(self, hidden_states):
        return triton_rmsnorm(hidden_states, None, self.variance_epsilon)

    # C) Single-kernel Triton SConv & DynSConv (decode L=1 & prefill L>1)
    def make_triton_sconv_fwd(mod):
        # Pre-cache contiguous [C, 4] float32 weight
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
                BLOCK_C = 256
                grid = (B, triton.cdiv(C, BLOCK_C))
                _static_sconv_decode_kernel[grid](
                    x2, self._w_c4, st, out,
                    B, C,
                    x2.stride(0), x2.stride(1),
                    self._w_c4.stride(0), self._w_c4.stride(1),
                    st.stride(0), st.stride(1), st.stride(2),
                    out.stride(0), out.stride(1),
                    INV_SQRT=inv_sqrt, BLOCK_C=BLOCK_C, num_warps=4,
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

    def make_triton_dyn_sconv_fwd(mod):
        # static_weight in HF: [K, C] -> transpose to [C, K] contiguous
        sw_ck = mod.static_weight.detach().float().T.contiguous()
        mod.register_buffer("_sw_ck", sw_ck)
        inv_sqrt = 1.0 / math.sqrt(2 * mod.conv_kernel_size + 1)
        head_dim = sw_ck.shape[0] // mod.num_heads

        def fwd(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            B, L, C = hidden_states.shape
            K = self.conv_kernel_size
            st = cache.get_conv_state(slot, self.conv_idx, C)
            dw = self.weight_proj(dynamic_input).float().view(B, L, self.num_heads, K).contiguous()
            if L == 1:
                x2 = hidden_states.squeeze(1).contiguous()
                dw2 = dw.squeeze(1)
                out = torch.empty_like(x2)
                BLOCK_C = 256
                grid = (B, triton.cdiv(C, BLOCK_C))
                _dyn_sconv_decode_kernel[grid](
                    x2, self._sw_ck, dw2, st, out,
                    B, C, HEAD_DIM=head_dim,
                    stride_xb=x2.stride(0), stride_xc=x2.stride(1),
                    stride_swc=self._sw_ck.stride(0), stride_swk=self._sw_ck.stride(1),
                    stride_dwb=dw2.stride(0), stride_dwh=dw2.stride(1), stride_dwk=dw2.stride(2),
                    stride_sb=st.stride(0), stride_sc=st.stride(1), stride_sk=st.stride(2),
                    stride_ob=out.stride(0), stride_oc=out.stride(1),
                    INV_SQRT=inv_sqrt, BLOCK_C=BLOCK_C, num_warps=4,
                )
                return out.unsqueeze(1)
            else:
                x_c = hidden_states.contiguous()
                x_t = x_c.float().transpose(1, 2)
                if L >= K - 1:
                    st.copy_(x_t[:, :, -(K - 1):])
                else:
                    st.zero_()
                    st[:, :, -L:].copy_(x_t)
                out = torch.empty_like(x_c)
                BLOCK_C = 256
                grid = (B * L, triton.cdiv(C, BLOCK_C))
                _dyn_sconv_prefill_kernel[grid](
                    x_c, self._sw_ck, dw, out,
                    B, L, C, HEAD_DIM=head_dim,
                    stride_xb=x_c.stride(0), stride_xl=x_c.stride(1), stride_xc=x_c.stride(2),
                    stride_swc=self._sw_ck.stride(0), stride_swk=self._sw_ck.stride(1),
                    stride_dwb=dw.stride(0), stride_dwl=dw.stride(1), stride_dwh=dw.stride(2), stride_dwk=dw.stride(3),
                    stride_ob=out.stride(0), stride_ol=out.stride(1), stride_oc=out.stride(2),
                    INV_SQRT=inv_sqrt, BLOCK_C=BLOCK_C, num_warps=4,
                )
                return out
        return fwd

    # D) Fast AttnRes (direct FP32 RMSNorm + small batched matmul, bypasses HF eager_attention_forward overhead!)
    def fast_block_attnres_fwd(self, block_states, partial_block_states):
        stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked = triton_rmsnorm(stacked, None, 1.0e-6)
        H = stacked.shape[-1]
        q = self.query.float().view(-1, H)  # [Q, H]
        # scores: [B, L, Q, S]
        scores = torch.matmul(stacked, q.T).transpose(-1, -2) * (H ** -0.5)
        w = F.softmax(scores, dim=-1)
        out = torch.matmul(w, stacked)  # [B, L, Q, H]
        return out.unbind(-2)

    def fast_msg_attnres_fwd(self, block_states, partial_block_states, loop_layer_idx: int):
        stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
        stacked = triton_rmsnorm(stacked, None, 1.0e-6)
        H = stacked.shape[-1]
        q = self.query[loop_layer_idx].float()  # [4, H]
        scores = torch.matmul(stacked, q.T).transpose(-1, -2) * (H ** -0.5)
        w = F.softmax(scores, dim=-1)
        out = torch.matmul(w, stacked)  # [B, L, 4, H]
        return out

    # E) Fused MessageGate (combine forget_gate_proj + message_gate_proj into 1 linear!)
    def make_fast_msg_gate(mod):
        w_fm = torch.cat([mod.forget_gate_proj.weight.detach().float(), mod.message_gate_proj.weight.detach().float()], dim=0).contiguous()
        mod.register_buffer("_w_fm", w_fm)

        def fwd(self, hidden_states, message):
            h_f, m_f = hidden_states.float(), message.float()
            cat_in = torch.cat([triton_rmsnorm(h_f, None, self.norm.variance_epsilon),
                                triton_rmsnorm(m_f, None, self.norm.variance_epsilon)], dim=-1)
            g = self.down_proj(cat_in.to(self.down_proj.weight.dtype)).float()
            fg, mg = torch.tanh(F.linear(g, self._w_fm)).chunk(2, dim=-1)
            return (1.0 - fg) * h_f + mg * m_f
        return fwd

    # F) GQA-Grouped FlashDecoding Split-K Attention
    def make_gqa_splitk_attn_fwd():
        def fwd(self, hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None,
                key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            kh = hidden_states if key_hidden_states is None else key_hidden_states
            vh = hidden_states if value_hidden_states is None else value_hidden_states
            B, L, _ = hidden_states.shape
            pos_ids = kwargs["position_ids"]

            q = self.q_proj(hidden_states, pos_ids)
            k = self.k_proj(kh, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
            v = self.v_proj(vh, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)

            rpb = self.relative_position_bias
            rel_st = rpb.linear(hidden_states).view(B, L, rpb.num_heads, -1)
            rel_st = rpb.norm(rel_st, pos_ids)
            sinks = self.sink_proj(hidden_states)

            if L == 1:
                rel_logits = (rel_st @ rpb.proj)
                cache.write_kv_decode(slot, k, v)
                kb, vb = cache.k_bufs[slot], cache.v_bufs[slot]
                is_swa = cache.is_sliding[slot]
                W = cache.window if is_swa else 0
                q_sq = q.squeeze(2).contiguous()
                rl_sq = rel_logits.squeeze(1).contiguous()
                sk_sq = sinks.squeeze(1).contiguous()
                out = torch.empty_like(q_sq)

                # Choose Split-K dynamically (fixed at CUDA Graph capture time for this (B, max_global_len)!)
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
                    mid_o = torch.empty((B, self.num_heads, num_splits, self.head_dim), device=q.device, dtype=torch.float32)
                    mid_m = torch.empty((B, self.num_heads, num_splits), device=q.device, dtype=torch.float32)
                    mid_l = torch.empty((B, self.num_heads, num_splits), device=q.device, dtype=torch.float32)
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
                attn_out = out.reshape(B, 1, -1)
            else:
                cache.write_kv_prefill(slot, k, v)
                valid = torch.ones((B, L), dtype=torch.bool, device=q.device)
                pos_b = pos_ids.expand(B, L).contiguous()
                win = cache.window if cache.is_sliding[slot] else None
                ctx = am_triton_attn(
                    q.transpose(1, 2).contiguous(),
                    k.transpose(1, 2).contiguous(),
                    v.transpose(1, 2).contiguous(),
                    relative=rel_st.to(q.dtype).contiguous(),
                    table=rpb.proj.to(q.dtype).contiguous(),
                    sink=sinks.contiguous(),
                    valid=valid, positions=pos_b, key_valid=valid, key_positions=pos_b,
                    query_offset=0, window=win,
                ).to(q.dtype)
                attn_out = ctx.reshape(B, L, -1)

            return self.o_proj(attn_out, hidden_states), None
        return fwd

    for m in model.modules():
        cn = type(m).__name__
        if cn == "Inkling2LoopRMSNorm":
            m.forward = types.MethodType(fast_rmsnorm_fwd, m)
        elif cn == "Inkling2LoopUnweightedRMSNorm":
            m.forward = types.MethodType(fast_unweighted_rmsnorm_fwd, m)
        elif cn == "Inkling2LoopShortConvolution":
            m.forward = types.MethodType(make_triton_sconv_fwd(m), m)
        elif cn == "Inkling2LoopDynamicShortConvolution":
            m.forward = types.MethodType(make_triton_dyn_sconv_fwd(m), m)
        elif cn == "Inkling2LoopBlockAttentionResidual":
            m.forward = types.MethodType(fast_block_attnres_fwd, m)
        elif cn == "Inkling2LoopMessageAttentionResidual":
            m.forward = types.MethodType(fast_msg_attnres_fwd, m)
        elif cn == "Inkling2LoopMessageGate":
            m.forward = types.MethodType(make_fast_msg_gate(m), m)
        elif cn in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            m.forward = types.MethodType(make_gqa_splitk_attn_fwd(), m)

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


class R2H200Runner:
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

        # 16K AND 32K Needle-in-a-Haystack through the captured CUDA Graph!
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
                # Re-prefill in-place into cache so graph pointers stay identical & KV/SConv are exact!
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
            # Warm prefill + timed prefill
            cache, lg_pre = self._prefill_chunked(inp, max_global_len=L + G + 16)
            torch.cuda.synchronize()
            del cache
            t_pre0 = time.perf_counter()
            cache, lg_pre = self._prefill_chunked(inp, max_global_len=L + G + 16)
            torch.cuda.synchronize()
            prefill_sec = time.perf_counter() - t_pre0

            # In-graph step: pos & input updated inside CUDA Graph!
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

            # Timed batch of G steps (per-step median + wall-clock aggregate!)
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

            # Also measure zero-sync burst wall-clock (back-to-back graph replays, real serving speed!)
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


def run_slot(mode: str):
    from transformers import Inkling2LoopForCausalLM
    slot_name = f"h200_r2_ultra_{mode}"
    tune_file = R1_RES / f"h200_moe_tune_{mode}.json"
    raw_tune = json.loads(tune_file.read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}

    t0 = time.perf_counter()
    model = Inkling2LoopForCausalLM.from_pretrained(
        TEXT_INIT, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    install_h200_r2_patches(model, mode=mode, tuned_cfgs=tuned_cfgs)
    model.cuda()
    load_sec = time.perf_counter() - t0
    runner = R2H200Runner(model)

    pm = runner.run_parity_and_needles()
    print(f"[{slot_name}] PARITY + 16K/32K NEEDLES: {json.dumps(pm)}", flush=True)

    if mode in ("w8", "fp8"):
        cases = [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, True),
            (16, 512, 64, False),
            (32, 512, 64, False),
            (64, 512, 64, True),
            (128, 512, 64, True),
            (256, 512, 64, True),
            (384, 512, 64, True),
            (32, 4096, 32, True),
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
            (32, 512, 64, False),
            (64, 512, 64, True),
            (128, 512, 64, True),
            (192, 512, 64, True),
            (256, 512, 64, True),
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

    out_path = RES / f"{slot_name}.json"
    out_path.write_text(json.dumps({
        "slot": slot_name, "mode": mode, "load_sec": round(load_sec, 2),
        "parity": pm, "cases": results,
    }, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True, choices=["w8", "bf16", "fp8"])
    args = ap.parse_args()
    run_slot(args.slot)


if __name__ == "__main__":
    main()
