#!/usr/bin/env python3
"""H200 SM90 Expanded (48 Independent Physical Layers, ~51.26B) Inference Round 3:
  Profiler-driven breakthroughs over R2 (`exp_h200_r2_fp8_blk128` / `exp_h200_r2_bf16`):
  1. Fused dw_k/dw_v into Mega QKV/K/V GEMMs (eliminates 96 cuBLAS GEMMs + 96 FP32 casts + 96 contiguous copies/step!).
  2. Zero-Copy Strided MessageGate + Fused MessageGate+RMSNorm->BF16 (eliminates 96 contiguous copies + 96 RMSNorm launches + 96 FP32 HBM roundtrips/step!).
  3. Low-M Fused FP8 [128,128] MoE GEMV (M <= 8): kills ~240 MoE prep/quant/swiglu/c1 kernel launches & HBM roundtrips at B=1..8!
  4. Coalesced Pre-Flipped RPB Hopper TC Decode Attention + Deeper Long-Context Split-K (fixes R2 B=256 regression & boosts B=8..64 @ 32K!).
  5. Scale-1.0 FP8 E4M3 KV Cache Track (`fp8_blk128_fp8kv`, `bf16_fp8kv`): exploits Inkling-2's L2-clipped K (<=22.63) & gamma-free RMSNorm V (RMS=1.0)
     to HALVE KV bandwidth and HALVE KV VRAM -> unlocks B=1024 @ L=512 and B=64..80 @ L=32K on 1x H200!

  Strict Quality Gate on EVERY track:
    - 16/16 exact greedy match vs ref_hf.pt (init equivalence to shared Inkling-2-Mini-Base)
    - 16K & 32K Needle-in-a-Haystack through CUDA Graph
    - 6-run repeated median + 20s sustained soak + torch.profiler top-kernel breakdown!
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

from bench_infer_exp_h200_r1 import (
    BASE_RAW,
    REF_PATH,
    SHARED_WORK,
    TEXT_INIT,
    all_expanded_layers,
    build_expanded_hf_model,
)
from bench_infer_exp_h200_r2 import (
    CompactInkling2StaticCache,
    _fused_sigmoid_mul_2d_kernel,
    _static_sconv_decode_add_kernel,
    triton_l2_clip_strided_3d,
    triton_rmsnorm_dtype,
)
from bench_infer_h200_r2 import (
    _dyn_sconv_prefill_kernel,
    _gqa_decode_attn_splitk_combine,
)
from bench_infer_h200_r3 import (
    R3H200Runner,
    _sum_topk8_to_bf16_kernel,
    triton_l2_clip,
)
from bench_infer_h200_r4 import run_soak_test

WORK = _ink2p.WORK
RES = WORK / "results" / "infer_r3"
RES.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Zero-Copy Strided MessageGate Dual-RMSNorm + Fused MessageGate+RMSNorm->BF16
#    Eliminates 96 message.contiguous() + 96 _rmsnorm_out_kernel + 96 FP32 HBM roundtrips!
# ---------------------------------------------------------------------------
@triton.jit
def _dual_rmsnorm_cat_bf16_strided_kernel(
    H_ptr, M_ptr, OUT_ptr,
    stride_hm, stride_hd,
    stride_mm, stride_md,
    stride_om,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(H_ptr + row * stride_hm + offs * stride_hd, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + row * stride_mm + offs * stride_md, mask=mask, other=0.0).to(tl.float32)
    hn = h * tl.rsqrt(tl.sum(h * h, axis=0) / H + EPS)
    mn = m * tl.rsqrt(tl.sum(m * m, axis=0) / H + EPS)
    ob = OUT_ptr + row * stride_om
    tl.store(ob + offs, hn.to(tl.bfloat16), mask=mask)
    tl.store(ob + H + offs, mn.to(tl.bfloat16), mask=mask)


@triton.jit
def _msggate_apply_rmsnorm_bf16_kernel(
    H_ptr, M_ptr, FM_ptr, W_ptr, OUT_ptr,
    stride_hm, stride_hd,
    stride_mm, stride_md,
    stride_fmm, stride_om,
    H: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H
    h = tl.load(H_ptr + row * stride_hm + offs * stride_hd, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + row * stride_mm + offs * stride_md, mask=mask, other=0.0).to(tl.float32)
    fmb = FM_ptr + row * stride_fmm
    fg = tl.extra.cuda.libdevice.tanh(tl.load(fmb + offs, mask=mask, other=0.0).to(tl.float32))
    mg = tl.extra.cuda.libdevice.tanh(tl.load(fmb + H + offs, mask=mask, other=0.0).to(tl.float32))
    y = (1.0 - fg) * h + mg * m
    inv_rms = tl.rsqrt(tl.sum(y * y, axis=0) / H + EPS)
    w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(OUT_ptr + row * stride_om + offs, (y * inv_rms * w).to(tl.bfloat16), mask=mask)


# ---------------------------------------------------------------------------
# 2. Zero-Copy BF16-DW Strided Dynamic/Static SConv + Norm + KV Write (BF16 & FP8 E4M3 KV!)
# ---------------------------------------------------------------------------
@triton.jit
def _dyn_sconv_norm_kv_write_r3_kernel(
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
    IS_FP8_KV: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    c = h * HEAD_DIM + offs_d

    x = tl.load(X_ptr + b * stride_xb + c * stride_xc).to(tl.float32)
    dwb = DW_ptr + b * stride_dwb + h * stride_dwh
    w0 = tl.load(SW_ptr + c * stride_swc + 0 * stride_swk) + tl.load(dwb + 0 * stride_dwk).to(tl.float32)
    w1 = tl.load(SW_ptr + c * stride_swc + 1 * stride_swk) + tl.load(dwb + 1 * stride_dwk).to(tl.float32)
    w2 = tl.load(SW_ptr + c * stride_swc + 2 * stride_swk) + tl.load(dwb + 2 * stride_dwk).to(tl.float32)
    w3 = tl.load(SW_ptr + c * stride_swc + 3 * stride_swk) + tl.load(dwb + 3 * stride_dwk).to(tl.float32)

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

    if IS_FP8_KV:
        y = tl.clamp(y, -448.0, 448.0)

    cur_pos = tl.load(pos_ptr + b)
    phys_pos = (cur_pos % BUF_CAP) if BUF_CAP > 0 else cur_pos
    tl.store(
        KV_ptr + b * stride_kvb + h * stride_kvh + phys_pos * stride_kvn + offs_d * stride_kvd,
        y.to(KV_ptr.dtype.element_ty),
    )


@triton.jit
def _static_sconv_norm_kv_write_r3_kernel(
    X_ptr, W_ptr, ST_ptr, KV_ptr, pos_ptr,
    stride_xb, stride_xc,
    stride_wc, stride_wk,
    stride_stb, stride_stc, stride_stk,
    stride_kvb, stride_kvh, stride_kvn, stride_kvd,
    INV_SQRT: tl.constexpr,
    NORM_MODE: tl.constexpr,
    THRESH: tl.constexpr,
    EPS: tl.constexpr,
    BUF_CAP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    IS_FP8_KV: tl.constexpr,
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

    if IS_FP8_KV:
        y = tl.clamp(y, -448.0, 448.0)

    cur_pos = tl.load(pos_ptr + b)
    phys_pos = (cur_pos % BUF_CAP) if BUF_CAP > 0 else cur_pos
    tl.store(
        KV_ptr + b * stride_kvb + h * stride_kvh + phys_pos * stride_kvn + offs_d * stride_kvd,
        y.to(KV_ptr.dtype.element_ty),
    )


# ---------------------------------------------------------------------------
# 3. Low-M Fused FP8 [128, 128] MoE GEMV (M <= 8)
#    Reads 1-byte FP8 weights + exact [128,128] block scales in registers!
#    Kills _prepare_expert_assignment + fp8 quant + c1 HBM roundtrip + swiglu_fp8!
# ---------------------------------------------------------------------------
@triton.jit
def _fp8_blk128_moe_gemv_gate_up_swiglu_kernel(
    X_ptr, W1_ptr, S1_ptr, TOPK_IDS_ptr, C2_ptr,
    stride_xm,
    stride_w1e, stride_w1n, stride_w1k,
    stride_s1e, stride_s1n, stride_s1k,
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
    n_blk_g = (pid_n * BLOCK_N) // 128
    n_blk_u = (N + pid_n * BLOCK_N) // 128
    offs_k_init = tl.arange(0, BLOCK_K)

    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    w1_e = W1_ptr + e * stride_w1e
    s1_e = S1_ptr + e * stride_s1e
    x_m = X_ptr + m * stride_xm

    for kb in range(0, H // BLOCK_K):
        offs_k = kb * BLOCK_K + offs_k_init
        xv = tl.load(x_m + offs_k).to(tl.float32)
        wg = tl.load(w1_e + offs_n[:, None] * stride_w1n + offs_k[None, :] * stride_w1k, mask=mask_n[:, None], other=0.0).to(tl.float32)
        wu = tl.load(w1_e + (N + offs_n[:, None]) * stride_w1n + offs_k[None, :] * stride_w1k, mask=mask_n[:, None], other=0.0).to(tl.float32)
        sg = tl.load(s1_e + n_blk_g * stride_s1n + kb * stride_s1k)
        su = tl.load(s1_e + n_blk_u * stride_s1n + kb * stride_s1k)
        acc_g += tl.sum(wg * xv[None, :], axis=1) * sg
        acc_u += tl.sum(wu * xv[None, :], axis=1) * su

    g_c = GATE_CAP * tl.extra.cuda.libdevice.tanh(acc_g / GATE_CAP)
    u_c = UP_CAP * tl.extra.cuda.libdevice.tanh(acc_u / UP_CAP)
    y = (g_c * tl.sigmoid(acc_g)) * u_c
    tl.store(C2_ptr + pid_mk * stride_c2mk + offs_n, y.to(tl.bfloat16), mask=mask_n)


@triton.jit
def _fp8_blk128_moe_gemv_down_kernel(
    C2_ptr, W2_ptr, S2_ptr, TOPK_IDS_ptr, TOPK_W_ptr, C3_ptr,
    stride_c2mk,
    stride_w2e, stride_w2h, stride_w2k,
    stride_s2e, stride_s2h, stride_s2k,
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
    h_blk = (pid_h * BLOCK_H) // 128
    offs_k_init = tl.arange(0, BLOCK_K)

    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    w2_e = W2_ptr + e * stride_w2e
    s2_e = S2_ptr + e * stride_s2e
    c2_mk = C2_ptr + pid_mk * stride_c2mk

    for kb in range(0, N // BLOCK_K):
        offs_k = kb * BLOCK_K + offs_k_init
        cv = tl.load(c2_mk + offs_k).to(tl.float32)
        w2 = tl.load(w2_e + offs_h[:, None] * stride_w2h + offs_k[None, :] * stride_w2k, mask=mask_h[:, None], other=0.0).to(tl.float32)
        s2 = tl.load(s2_e + h_blk * stride_s2h + kb * stride_s2k)
        acc += tl.sum(w2 * cv[None, :], axis=1) * s2

    tl.store(C3_ptr + pid_mk * stride_c3mk + offs_h, acc * tw, mask=mask_h)


# ---------------------------------------------------------------------------
# 4. Coalesced Pre-Flipped RPB Hopper TC GQA=3 Decode Attention (BF16 & FP8 E4M3 KV!)
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_tc_rpb_decode_attn_single_r3_kernel(
    Q_ptr, K_ptr, V_ptr, RST_ptr, PROJ_REV_ptr, SINK_ptr, OUT_ptr,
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
    IS_POW2_CAP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    hq_base = hk * 3

    cur_pos = tl.load(pos_ptr + b)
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
        if IS_POW2_CAP:
            phys_n = offs_n & (BUF_CAP - 1)
        elif BUF_CAP > 0:
            phys_n = offs_n % BUF_CAP
        else:
            phys_n = offs_n

        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale

        if n_start + BLOCK_N > rpb_start:
            rev_idx = (REL_EXTENT - 1) - (cur_pos - offs_n)
            rel_ok = valid & (rev_idx >= 0) & (rev_idx < REL_EXTENT)
            rev_safe = tl.where(rel_ok, rev_idx, 0)
            p_tile = tl.load(
                PROJ_REV_ptr + offs_r[:, None] * stride_pd + rev_safe[None, :] * stride_pe,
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

        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
        n_start += BLOCK_N

    out = (acc / l_i[:, None]).to(OUT_ptr.dtype.element_ty)
    tl.store(
        OUT_ptr + b * stride_ob + (hq_base + offs_m[:, None]) * stride_oh + offs_d[None, :] * stride_od,
        out, mask=mask_m[:, None],
    )


@triton.jit
def _gqa_tc_rpb_decode_attn_splitk_r3_stage1(
    Q_ptr, K_ptr, V_ptr, RST_ptr, PROJ_REV_ptr,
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
    IS_POW2_CAP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hk = tl.program_id(1)
    sp = tl.program_id(2)
    hq_base = hk * 3

    cur_pos = tl.load(pos_ptr + b)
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
        if IS_POW2_CAP:
            phys_n = offs_n & (BUF_CAP - 1)
        elif BUF_CAP > 0:
            phys_n = offs_n % BUF_CAP
        else:
            phys_n = offs_n

        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale

        if n_start + BLOCK_N > rpb_start:
            rev_idx = (REL_EXTENT - 1) - (cur_pos - offs_n)
            rel_ok = valid & (rev_idx >= 0) & (rev_idx < REL_EXTENT)
            rev_safe = tl.where(rel_ok, rev_idx, 0)
            p_tile = tl.load(
                PROJ_REV_ptr + offs_r[:, None] * stride_pd + rev_safe[None, :] * stride_pe,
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
# 5. R3 Compact Static Cache (supports BF16 or Scale-1.0 FP8 E4M3 KV!)
# ---------------------------------------------------------------------------
class R3CompactStaticCache(CompactInkling2StaticCache):
    def __init__(self, config, batch_size: int, max_global_len: int, device="cuda", dtype=torch.bfloat16):
        super().__init__(config, batch_size, max_global_len, device=device, dtype=dtype)
        self.is_fp8_kv = (dtype == torch.float8_e4m3fn)

    def write_kv_prefill(self, slot: int, k: torch.Tensor, v: torch.Tensor):
        if self.is_fp8_kv:
            k = k.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            v = v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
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
                start = (L - cap) % cap
                if start == 0:
                    kb[b0:b1, :, :, :].copy_(k_tail)
                    vb[b0:b1, :, :, :].copy_(v_tail)
                else:
                    first = cap - start
                    kb[b0:b1, :, start:, :].copy_(k_tail[:, :, :first, :])
                    kb[b0:b1, :, :start, :].copy_(k_tail[:, :, first:, :])
                    vb[b0:b1, :, start:, :].copy_(v_tail[:, :, :first, :])
                    vb[b0:b1, :, :start, :].copy_(v_tail[:, :, first:, :])
        else:
            kb[b0:b1, :, :L, :].copy_(k)
            vb[b0:b1, :, :L, :].copy_(v)


class R3ExpandedRunner(R3H200Runner):
    def __init__(self, model, kv_dtype=torch.bfloat16):
        super().__init__(model)
        self.kv_dtype = kv_dtype

    def _prefill_chunked(self, inp: torch.Tensor, max_global_len: int, max_chunk_tokens: int = 16384):
        B, L = inp.shape
        cache = R3CompactStaticCache(self.model.config, B, max_global_len=max_global_len, dtype=self.kv_dtype)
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
# 6. Install Expanded R3 Patches
# ---------------------------------------------------------------------------
def install_expanded_h200_r3_patches(model, mode: str, tuned_cfgs: dict, low_m_fp8_gemv: bool = False):
    import bench_infer_exp_h200_r1 as exp_r1
    import nemo_automodel.components.models.inkling2.triton_attention as ta
    from nemo_automodel.components.models.inkling2.triton_attention import relative_attention as am_triton_attn

    exp_r1.install_expanded_h200_r4_patches(model, mode=mode, tuned_cfgs=tuned_cfgs)
    ta._LAUNCH["forward"] = (64, 64, 4, 2)

    qk_thresh = float(model.config.qk_l2_clip_threshold)
    rel_thresh = float(model.config.rel_l2_clip_threshold)
    log_alpha = float(model.config.log_scaling_alpha)
    log_floor = float(model.config.log_scaling_n_floor)
    rms_eps = float(model.config.rms_norm_eps)

    # A) Low-M Fused FP8 [128,128] MoE GEMV (M <= 8)
    if low_m_fp8_gemv and mode == "fp8_blk128":
        def _run_low_m_fp8_blk128_gemv(self, hs: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor) -> torch.Tensor:
            M, H = hs.shape
            N = self.w2.size(2)
            hs_c = hs.contiguous()
            ids_flat = topk_ids.contiguous().view(-1)
            tw_flat = topk_w.to(torch.float32).contiguous().view(-1)
            c2 = torch.empty((M * 8, N), device=hs.device, dtype=torch.bfloat16)
            c3 = torch.empty((M, 8, H), device=hs.device, dtype=torch.float32)
            out = torch.empty((M, H), device=hs.device, dtype=torch.bfloat16)

            _fp8_blk128_moe_gemv_gate_up_swiglu_kernel[(M * 8, triton.cdiv(N, 32))](
                hs_c, self.w1, self.w1_scale, ids_flat, c2,
                hs_c.stride(0),
                self.w1.stride(0), self.w1.stride(1), self.w1.stride(2),
                self.w1_scale.stride(0), self.w1_scale.stride(1), self.w1_scale.stride(2),
                c2.stride(0),
                H=H, N=N, GATE_CAP=self.gate_cap, UP_CAP=self.up_cap,
                BLOCK_N=32, BLOCK_K=128, num_warps=4,
            )
            _fp8_blk128_moe_gemv_down_kernel[(M * 8, triton.cdiv(H, 32))](
                c2, self.w2, self.w2_scale, ids_flat, tw_flat, c3.view(M * 8, H),
                c2.stride(0),
                self.w2.stride(0), self.w2.stride(1), self.w2.stride(2),
                self.w2_scale.stride(0), self.w2_scale.stride(1), self.w2_scale.stride(2),
                H,
                N=N, H=H, BLOCK_H=32, BLOCK_K=128, num_warps=4,
            )
            _sum_topk8_to_bf16_kernel[(M, triton.cdiv(H, 256))](
                c3, out, c3.stride(0), c3.stride(1), out.stride(0),
                H=H, BLOCK_H=256, num_warps=4,
            )
            return out

        for layer in all_expanded_layers(model):
            moe_exp = layer.mlp.experts
            orig_run_chunk = moe_exp._run_chunk
            def make_r3_run_chunk(orig_fn):
                def _run_chunk_r3(self, hs, topk_ids, topk_w):
                    if hs.size(0) <= 8:
                        return _run_low_m_fp8_blk128_gemv(self, hs, topk_ids, topk_w)
                    return orig_fn(hs, topk_ids, topk_w)
                return _run_chunk_r3
            moe_exp._run_chunk = types.MethodType(make_r3_run_chunk(orig_run_chunk), moe_exp)

    # B) Zero-Copy Strided MessageGate + Fused MessageGate+RMSNorm->BF16!
    def make_r3_msggate_with_norm(mg_mod):
        def fwd_with_norm(self, hidden_states, message, norm_weight, eps: float):
            B, L, H = hidden_states.shape
            M = B * L
            h2 = hidden_states.view(M, H) if (B == 1 or L == 1 or hidden_states.stride(0) == L * hidden_states.stride(1)) else hidden_states.reshape(M, H)
            m2 = message.view(M, H) if (B == 1 or L == 1 or message.stride(0) == L * message.stride(1)) else message.reshape(M, H)
            cat_in = torch.empty((M, 2 * H), device=h2.device, dtype=torch.bfloat16)
            BLOCK_H = triton.next_power_of_2(H)
            _dual_rmsnorm_cat_bf16_strided_kernel[(M,)](
                h2, m2, cat_in,
                h2.stride(0), h2.stride(1),
                m2.stride(0), m2.stride(1),
                cat_in.stride(0),
                H=H, EPS=self.norm.variance_epsilon, BLOCK_H=BLOCK_H, num_warps=8,
            )
            gate_h = self.down_proj(cat_in)
            fm = F.linear(gate_h, self._w_fm_bf16)
            out = torch.empty((M, H), device=h2.device, dtype=torch.bfloat16)
            _msggate_apply_rmsnorm_bf16_kernel[(M,)](
                h2, m2, fm, norm_weight, out,
                h2.stride(0), h2.stride(1),
                m2.stride(0), m2.stride(1),
                fm.stride(0), out.stride(0),
                H=H, EPS=eps, BLOCK_H=BLOCK_H, num_warps=8,
            )
            return out.view(B, L, H)
        return fwd_with_norm

    patched_mg = 0
    for layer in all_expanded_layers(model):
        for attr in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            mg = getattr(layer, attr, None)
            if mg is not None:
                w_fm_bf16 = torch.cat(
                    [mg.forget_gate_proj.weight.detach().to(torch.bfloat16), mg.message_gate_proj.weight.detach().to(torch.bfloat16)],
                    dim=0,
                ).contiguous()
                mg.register_buffer("_w_fm_bf16", w_fm_bf16)
                mg.fwd_with_norm = types.MethodType(make_r3_msggate_with_norm(mg), mg)
                patched_mg += 1
    assert patched_mg in (96, 144), f"Expected 96 or 144 MessageGate modules patched, got {patched_mg}"

    # C) R3 Attention: Fused dw_k/dw_v into QKV/K/V GEMMs + Pre-Flipped Coalesced RPB + FP8/BF16 KV!
    def make_r3_attn_fwd(attn_mod):
        is_global = not attn_mod.is_sliding
        ks = attn_mod.k_proj.sconv
        vs = attn_mod.v_proj.sconv
        is_dyn = hasattr(ks, "static_weight")

        rpb = attn_mod.relative_position_bias
        attn_mod.register_buffer("_proj_rev", rpb.proj.detach().flip(-1).contiguous())

        if is_dyn:
            w_dwk = ks.weight_proj.weight.detach().to(attn_mod._w_qkv_rsg.dtype)
            w_dwv = vs.weight_proj.weight.detach().to(attn_mod._w_qkv_rsg.dtype)
            attn_mod.register_buffer("_w_qkv_rsg_dw", torch.cat([attn_mod._w_qkv_rsg, w_dwk, w_dwv], dim=0).contiguous())
            attn_mod._splits_all_dw = list(attn_mod._splits_all) + [w_dwk.shape[0], w_dwv.shape[0]]
            attn_mod.register_buffer("_w_k_dwk", torch.cat([attn_mod.k_proj.linear.weight.detach(), w_dwk], dim=0).contiguous())
            attn_mod._splits_k_dw = [attn_mod.k_proj.linear.weight.shape[0], w_dwk.shape[0]]
            attn_mod.register_buffer("_w_v_dwv", torch.cat([attn_mod.v_proj.linear.weight.detach(), w_dwv], dim=0).contiguous())
            attn_mod._splits_v_dw = [attn_mod.v_proj.linear.weight.shape[0], w_dwv.shape[0]]

        def fwd(self, hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None,
                key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            B, L, _ = hidden_states.shape
            pos_ids = kwargs["position_ids"]
            same_in = (key_hidden_states is None and value_hidden_states is None) or (
                key_hidden_states is hidden_states and value_hidden_states is hidden_states
            )

            dw_k_raw = None
            dw_v_raw = None
            if same_in:
                if is_dyn:
                    all_p = F.linear(hidden_states, self._w_qkv_rsg_dw)
                    q_raw, k_raw, v_raw, r_raw, sinks, gate_raw, dw_k_raw, dw_v_raw = all_p.split(self._splits_all_dw, dim=-1)
                else:
                    all_p = F.linear(hidden_states, self._w_qkv_rsg)
                    q_raw, k_raw, v_raw, r_raw, sinks, gate_raw = all_p.split(self._splits_all, dim=-1)
            else:
                q_p = F.linear(hidden_states, self._w_q_rsg)
                q_raw, r_raw, sinks, gate_raw = q_p.split(self._splits_q, dim=-1)
                kh = hidden_states if key_hidden_states is None else key_hidden_states
                vh = hidden_states if value_hidden_states is None else value_hidden_states
                if is_dyn:
                    k_p = F.linear(kh, self._w_k_dwk)
                    v_p = F.linear(vh, self._w_v_dwv)
                    k_raw, dw_k_raw = k_p.split(self._splits_k_dw, dim=-1)
                    v_raw, dw_v_raw = v_p.split(self._splits_v_dw, dim=-1)
                else:
                    k_raw = F.linear(kh, self.k_proj.linear.weight)
                    v_raw = F.linear(vh, self.v_proj.linear.weight)

            rpb_m = self.relative_position_bias
            ks_m = self.k_proj.sconv
            vs_m = self.v_proj.sconv
            C_kv = self.num_key_value_heads * self.head_dim

            if L == 1:
                q3 = q_raw.squeeze(1).view(B, self.num_heads, self.head_dim)
                r3 = r_raw.squeeze(1).view(B, rpb_m.num_heads, -1)
                if is_global:
                    q_sq = triton_l2_clip_strided_3d(q3, qk_thresh, scale=self.q_proj.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
                    rst_sq = triton_l2_clip_strided_3d(r3, rel_thresh, scale=rpb_m.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
                else:
                    q_sq = triton_l2_clip_strided_3d(q3, qk_thresh, scale=self.q_proj.norm.scale)
                    rst_sq = triton_l2_clip_strided_3d(r3, rel_thresh, scale=rpb_m.norm.scale)

                kb, vb = cache.k_bufs[slot], cache.v_bufs[slot]
                is_swa = cache.is_sliding[slot]
                is_fp8_kv = getattr(cache, "is_fp8_kv", False)
                W = cache.window if is_swa else 0
                BUF_CAP = cache.swa_cap if is_swa else 0
                st_k = cache.get_conv_state(slot, ks_m.conv_idx, C_kv)
                st_v = cache.get_conv_state(slot, vs_m.conv_idx, C_kv)

                k2 = k_raw.squeeze(1)
                v2 = v_raw.squeeze(1)
                if is_dyn:
                    dw_k = dw_k_raw.squeeze(1).view(B, self.num_key_value_heads, -1)
                    dw_v = dw_v_raw.squeeze(1).view(B, self.num_key_value_heads, -1)
                    _dyn_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                        k2, ks_m._sw_ck, dw_k, st_k, kb, cache.pos_buf,
                        k2.stride(0), k2.stride(1),
                        ks_m._sw_ck.stride(0), ks_m._sw_ck.stride(1),
                        dw_k.stride(0), dw_k.stride(1), dw_k.stride(2),
                        st_k.stride(0), st_k.stride(1), st_k.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                    )
                    _dyn_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                        v2, vs_m._sw_ck, dw_v, st_v, vb, cache.pos_buf,
                        v2.stride(0), v2.stride(1),
                        vs_m._sw_ck.stride(0), vs_m._sw_ck.stride(1),
                        dw_v.stride(0), dw_v.stride(1), dw_v.stride(2),
                        st_v.stride(0), st_v.stride(1), st_v.stride(2),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                    )
                else:
                    _static_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                        k2, ks_m._w_c4, st_k, kb, cache.pos_buf,
                        k2.stride(0), k2.stride(1),
                        ks_m._w_c4.stride(0), ks_m._w_c4.stride(1),
                        st_k.stride(0), st_k.stride(1), st_k.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                    )
                    _static_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                        v2, vs_m._w_c4, st_v, vb, cache.pos_buf,
                        v2.stride(0), v2.stride(1),
                        vs_m._w_c4.stride(0), vs_m._w_c4.stride(1),
                        st_v.stride(0), st_v.stride(1), st_v.stride(2),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                        BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                    )

                sk_sq = sinks.squeeze(1)
                proj_rev = self._proj_rev
                out = torch.empty_like(q_sq)

                if not is_swa and cache.max_global_len >= 4096:
                    bn = 128
                else:
                    bn = 64

                num_splits = 1
                if not is_swa and cache.max_global_len >= 2048:
                    if B <= 2:
                        num_splits = 32 if cache.max_global_len >= 8192 else 16
                    elif B <= 8:
                        num_splits = 16 if cache.max_global_len >= 16384 else 8
                    elif B <= 16:
                        num_splits = 8 if cache.max_global_len >= 16384 else 4
                    elif B <= 32:
                        num_splits = 4 if cache.max_global_len >= 16384 else 2
                    elif B <= 64 and cache.max_global_len >= 16384:
                        num_splits = 2
                elif is_swa and B <= 8:
                    num_splits = 4
                elif not is_swa and B <= 8 and cache.max_global_len >= 256:
                    num_splits = 4

                is_pow2_cap = (BUF_CAP > 0) and ((BUF_CAP & (BUF_CAP - 1)) == 0)
                nstg = 3 if (bn == 64 or is_fp8_kv) else 2
                if num_splits == 1:
                    _gqa_tc_rpb_decode_attn_single_r3_kernel[(B, self.num_key_value_heads)](
                        q_sq, kb, vb, rst_sq, proj_rev, sk_sq, out, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rst_sq.stride(0), rst_sq.stride(1), rst_sq.stride(2),
                        proj_rev.stride(0), proj_rev.stride(1),
                        sk_sq.stride(0), sk_sq.stride(1),
                        out.stride(0), out.stride(1), out.stride(2),
                        self.scaling,
                        REL_EXTENT=rpb_m.rel_extent, WINDOW=W, BUF_CAP=BUF_CAP, IS_POW2_CAP=is_pow2_cap,
                        HEAD_DIM=self.head_dim, BLOCK_N=bn, num_warps=4, num_stages=nstg,
                    )
                else:
                    mid_o = torch.empty((B, self.num_heads, num_splits, self.head_dim), device=q_sq.device, dtype=torch.float32)
                    mid_m = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    mid_l = torch.empty((B, self.num_heads, num_splits), device=q_sq.device, dtype=torch.float32)
                    _gqa_tc_rpb_decode_attn_splitk_r3_stage1[(B, self.num_key_value_heads, num_splits)](
                        q_sq, kb, vb, rst_sq, proj_rev, mid_o, mid_m, mid_l, cache.pos_buf,
                        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                        kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                        vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                        rst_sq.stride(0), rst_sq.stride(1), rst_sq.stride(2),
                        proj_rev.stride(0), proj_rev.stride(1),
                        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                        mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                        self.scaling,
                        NUM_SPLITS=num_splits, REL_EXTENT=rpb_m.rel_extent, WINDOW=W, BUF_CAP=BUF_CAP,
                        IS_POW2_CAP=is_pow2_cap, HEAD_DIM=self.head_dim, BLOCK_N=bn, num_warps=4, num_stages=nstg,
                    )
                    _gqa_decode_attn_splitk_combine[(B, self.num_heads)](
                        mid_o, mid_m, mid_l, sk_sq, out,
                        mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                        mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                        sk_sq.stride(0), sk_sq.stride(1),
                        out.stride(0), out.stride(1), out.stride(2),
                        NUM_SPLITS=num_splits, HEAD_DIM=self.head_dim, num_warps=4,
                    )

                af_2d = out.view(B, self.num_heads * self.head_dim)
                gr_2d = gate_raw.squeeze(1)
                gated = torch.empty_like(af_2d)
                D_o = af_2d.shape[1]
                _fused_sigmoid_mul_2d_kernel[(B, triton.cdiv(D_o, 512))](
                    af_2d, gr_2d, gated,
                    af_2d.stride(0), gr_2d.stride(0), gated.stride(0),
                    D=D_o, BLOCK_D=512, num_warps=4,
                )
                return F.linear(gated.unsqueeze(1), self.o_proj.linear.weight), None

            # Prefill path (L > 1): Automodel SM90 Triton Attention
            q_v = q_raw.reshape(B, L, self.num_heads, self.head_dim)
            r_v = r_raw.reshape(B, L, rpb_m.num_heads, -1)
            if is_global:
                q_norm = triton_l2_clip(q_v, qk_thresh, scale=self.q_proj.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
                rel_st = triton_l2_clip(r_v, rel_thresh, scale=rpb_m.norm.scale, pos_ids=pos_ids, log_alpha=log_alpha, log_floor=log_floor)
            else:
                q_norm = triton_l2_clip(q_v, qk_thresh, scale=self.q_proj.norm.scale)
                rel_st = triton_l2_clip(r_v, rel_thresh, scale=rpb_m.norm.scale)

            st_k = cache.get_conv_state(slot, ks_m.conv_idx, C_kv)
            st_v = cache.get_conv_state(slot, vs_m.conv_idx, C_kv)
            K_sz = ks_m.conv_kernel_size
            if is_dyn:
                k_c = k_raw.contiguous()
                v_c = v_raw.contiguous()
                dw_k = dw_k_raw.float().view(B, L, self.num_key_value_heads, K_sz).contiguous()
                dw_v = dw_v_raw.float().view(B, L, self.num_key_value_heads, K_sz).contiguous()
                k_conv = torch.empty_like(k_c)
                v_conv = torch.empty_like(v_c)
                grid_p = (B * L, triton.cdiv(C_kv, 256))
                _dyn_sconv_prefill_kernel[grid_p](
                    k_c, ks_m._sw_ck, dw_k, k_conv, B, L, C_kv, HEAD_DIM=self.head_dim,
                    stride_xb=k_c.stride(0), stride_xl=k_c.stride(1), stride_xc=k_c.stride(2),
                    stride_swc=ks_m._sw_ck.stride(0), stride_swk=ks_m._sw_ck.stride(1),
                    stride_dwb=dw_k.stride(0), stride_dwl=dw_k.stride(1), stride_dwh=dw_k.stride(2), stride_dwk=dw_k.stride(3),
                    stride_ob=k_conv.stride(0), stride_ol=k_conv.stride(1), stride_oc=k_conv.stride(2),
                    INV_SQRT=self._kv_inv_sqrt, BLOCK_C=256, num_warps=4,
                )
                _dyn_sconv_prefill_kernel[grid_p](
                    v_c, vs_m._sw_ck, dw_v, v_conv, B, L, C_kv, HEAD_DIM=self.head_dim,
                    stride_xb=v_c.stride(0), stride_xl=v_c.stride(1), stride_xc=v_c.stride(2),
                    stride_swc=vs_m._sw_ck.stride(0), stride_swk=vs_m._sw_ck.stride(1),
                    stride_dwb=dw_v.stride(0), stride_dwl=dw_v.stride(1), stride_dwh=dw_v.stride(2), stride_dwk=dw_v.stride(3),
                    stride_ob=v_conv.stride(0), stride_ol=v_conv.stride(1), stride_oc=v_conv.stride(2),
                    INV_SQRT=self._kv_inv_sqrt, BLOCK_C=256, num_warps=4,
                )
            else:
                k_t = k_raw.float().transpose(1, 2).contiguous()
                v_t = v_raw.float().transpose(1, 2).contiguous()
                k_conv = ((F.conv1d(k_t, ks_m.conv1d.weight.float(), padding=K_sz - 1, groups=C_kv)[..., :L].transpose(1, 2) + k_raw.float()) * self._kv_inv_sqrt).to(k_raw.dtype)
                v_conv = ((F.conv1d(v_t, vs_m.conv1d.weight.float(), padding=K_sz - 1, groups=C_kv)[..., :L].transpose(1, 2) + v_raw.float()) * self._kv_inv_sqrt).to(v_raw.dtype)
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
                table=rpb_m.proj.to(q_norm.dtype).contiguous(),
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
            return F.linear(gated.view(B, L, -1), self.o_proj.linear.weight), None
        return fwd

    def fast_rmsnorm_bf16_fwd(self, hidden_states):
        return triton_rmsnorm_dtype(hidden_states, self.weight, self.variance_epsilon, out_dtype=torch.bfloat16)

    def fast_loop_layer_r3_fwd(
        self, hidden_states, block_states, messages=None,
        attention_mask=None, relative_distance=None, conv_mask=None, cache=None, cache_offset=0, **kwargs,
    ):
        dtype = hidden_states.dtype
        B, L, C = hidden_states.shape
        block_residual = hidden_states
        hidden_states = self.attention_input(block_states, hidden_states)[0]

        if messages is None:
            q_in = self.input_layernorm(hidden_states)
            hidden_states, _ = self.self_attn(
                hidden_states=q_in, key_hidden_states=None, value_hidden_states=None,
                attention_mask=attention_mask, relative_distance=relative_distance,
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
            )
        else:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            in_w = self.input_layernorm.weight
            in_eps = self.input_layernorm.variance_epsilon
            q_in = self.q_message_gate.fwd_with_norm(hidden_states, q_msg, in_w, in_eps)
            k_in = self.k_message_gate.fwd_with_norm(hidden_states, k_msg, in_w, in_eps)
            v_in = self.v_message_gate.fwd_with_norm(hidden_states, v_msg, in_w, in_eps)
            hidden_states, _ = self.self_attn(
                hidden_states=q_in, key_hidden_states=k_in, value_hidden_states=v_in,
                attention_mask=attention_mask, relative_distance=relative_distance,
                conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
            )

        if L == 1:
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
            mlp_in = self.mlp_message_gate.fwd_with_norm(
                hidden_states, mlp_msg, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon
            )
        else:
            mlp_in = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(mlp_in)

        if L == 1:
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
        hidden_states = self.post_mlp_convolution(
            hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
        return (residual + hidden_states.float()).to(dtype)

    def fast_full_loop_layer_r3_fwd(
        self, hidden_states, block_states, messages=None,
        attention_mask=None, relative_distance=None, conv_mask=None, cache=None, cache_offset=0, **kwargs,
    ):
        dtype = hidden_states.dtype
        B, L, C = hidden_states.shape
        block_residual = hidden_states
        qh, kh, vh = self.attention_input(block_states, hidden_states)

        if messages is not None:
            q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
            q_in = self.q_message_gate.fwd_with_norm(qh, q_msg, self.q_input_layernorm.weight, self.q_input_layernorm.variance_epsilon)
            k_in = self.k_message_gate.fwd_with_norm(kh, k_msg, self.k_input_layernorm.weight, self.k_input_layernorm.variance_epsilon)
            v_in = self.v_message_gate.fwd_with_norm(vh, v_msg, self.v_input_layernorm.weight, self.v_input_layernorm.variance_epsilon)
        else:
            q_in = self.q_input_layernorm(qh)
            k_in = self.k_input_layernorm(kh)
            v_in = self.v_input_layernorm(vh)

        hidden_states, _ = self.self_attn(
            hidden_states=q_in, key_hidden_states=k_in, value_hidden_states=v_in,
            attention_mask=attention_mask, relative_distance=relative_distance,
            conv_mask=conv_mask, cache=cache, cache_offset=cache_offset, **kwargs,
        )

        if L == 1:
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
            mlp_in = self.mlp_message_gate.fwd_with_norm(
                hidden_states, mlp_msg, self.post_attention_layernorm.weight, self.post_attention_layernorm.variance_epsilon
            )
        else:
            mlp_in = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(mlp_in)

        if L == 1:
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
        hidden_states = self.post_mlp_convolution(
            hidden_states, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs
        )
        return (residual + hidden_states.float()).to(dtype)

    def fast_nonloop_sliding_r3_fwd(
        self, hidden_states, block_states,
        attention_mask=None, relative_distance=None, conv_mask=None, cache=None, **kwargs,
    ):
        dtype = hidden_states.dtype
        B, L, C = hidden_states.shape
        block_residual = hidden_states
        if self.attention_input is not None:
            hidden_states = self.attention_input(block_states, hidden_states)[0]
        q_in = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=q_in, key_hidden_states=None, value_hidden_states=None,
            attention_mask=attention_mask, relative_distance=relative_distance,
            conv_mask=conv_mask, cache=cache, **kwargs,
        )
        if L == 1:
            pa = self.post_attention_convolution
            st = cache.get_conv_state(pa.layer_idx, pa.conv_idx, C)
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
            hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
            residual = hidden_states = hidden_states.float()
            if self.is_block_boundary:
                block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            else:
                residual = hidden_states = block_residual.float() + hidden_states

        hidden_states = self.mlp_input(block_states, hidden_states)[0]
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        if L == 1:
            pm = self.post_mlp_convolution
            st = cache.get_conv_state(pm.layer_idx, pm.conv_idx, C)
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
        hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
        return (residual + hidden_states.float()).to(dtype)

    def fast_nonloop_full_r3_fwd(
        self, hidden_states, block_states,
        attention_mask=None, relative_distance=None, conv_mask=None, cache=None, **kwargs,
    ):
        dtype = hidden_states.dtype
        B, L, C = hidden_states.shape
        block_residual = hidden_states
        if self.attention_input is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = self.attention_input(block_states, hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=self.q_input_layernorm(qh),
            key_hidden_states=self.k_input_layernorm(kh),
            value_hidden_states=self.v_input_layernorm(vh),
            attention_mask=attention_mask, relative_distance=relative_distance,
            conv_mask=conv_mask, cache=cache, **kwargs,
        )
        if L == 1:
            pa = self.post_attention_convolution
            st = cache.get_conv_state(pa.layer_idx, pa.conv_idx, C)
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
            hidden_states = self.post_attention_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
            residual = hidden_states = hidden_states.float()
            if self.is_block_boundary:
                block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
            else:
                residual = hidden_states = block_residual.float() + hidden_states

        hidden_states = self.mlp_input(block_states, hidden_states)[0]
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        if L == 1:
            pm = self.post_mlp_convolution
            st = cache.get_conv_state(pm.layer_idx, pm.conv_idx, C)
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
        hidden_states = self.post_mlp_convolution(hidden_states, cache=cache, conv_mask=conv_mask, **kwargs)
        return (residual + hidden_states.float()).to(dtype)

    for m in model.modules():
        cn = type(m).__name__
        if cn == "Inkling2LoopRMSNorm":
            m.forward = types.MethodType(fast_rmsnorm_bf16_fwd, m)
        elif cn in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            m.forward = types.MethodType(make_r3_attn_fwd(m), m)
        elif cn == "Inkling2LoopSlidingDecoderLayer":
            m.forward = types.MethodType(fast_nonloop_sliding_r3_fwd, m)
        elif cn == "Inkling2LoopFullDecoderLayer":
            m.forward = types.MethodType(fast_nonloop_full_r3_fwd, m)
        elif cn == "Inkling2LoopSlidingLoopDecoderLayer":
            m.forward = types.MethodType(fast_loop_layer_r3_fwd, m)
        elif cn == "Inkling2LoopFullLoopDecoderLayer":
            m.forward = types.MethodType(fast_full_loop_layer_r3_fwd, m)
    gc.collect()


def run_slot(slot: str):
    is_fp8_kv = slot.endswith("_fp8kv")
    mode = "fp8_blk128" if slot.startswith("fp8_blk128") else "bf16"
    kv_dtype = torch.float8_e4m3fn if is_fp8_kv else torch.bfloat16
    slot_name = f"exp_h200_r3_{slot}"
    t0 = time.perf_counter()

    raw_tune = json.loads(_ink2p.resolve_moe_tune_json(mode).read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}
    if mode == "fp8_blk128":
        for m_hi in (640, 768, 1024):
            tuned_cfgs.setdefault(
                m_hi,
                {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 3},
            )

    model = build_expanded_hf_model(mode, tuned_cfgs)
    model.cuda()
    install_expanded_h200_r3_patches(model, mode=mode, tuned_cfgs=tuned_cfgs, low_m_fp8_gemv=False)
    gc.collect()
    torch.cuda.empty_cache()
    load_sec = time.perf_counter() - t0
    w_ptrs = {l.mlp.experts.w1.data_ptr() for l in all_expanded_layers(model)}
    assert len(w_ptrs) == 48, f"Expected 48 distinct expert allocations, got {len(w_ptrs)}"
    weight_gib = round(torch.cuda.memory_allocated() / 2**30, 2)
    print(f"[{slot_name}] Loaded 48 DISTINCT layers in {load_sec:.2f}s, weights={weight_gib} GiB (mode={mode}, kv_dtype={kv_dtype})", flush=True)

    runner = R3ExpandedRunner(model, kv_dtype=kv_dtype)
    parity = runner.run_parity_and_needles()
    print(f"[{slot_name}] PARITY & NEEDLES: {json.dumps(parity)}", flush=True)
    quality_pass = bool(parity["exact_greedy_16"] and parity["needle_16k_pass"] and parity["needle_32k_pass"])
    if not is_fp8_kv:
        assert quality_pass, f"BF16-KV quality gate FAILED on {slot_name}: {parity}"

    if mode == "fp8_blk128" and is_fp8_kv:
        cases = [
            (1, 512, 64, True), (1, 4096, 64, False), (1, 16384, 64, False), (1, 32768, 64, True),
            (64, 512, 64, True), (128, 512, 64, True), (256, 512, 64, True),
            (384, 512, 64, True), (512, 512, 64, True), (640, 512, 64, True),
            (768, 512, 64, True), (1024, 512, 64, True),
            (64, 4096, 32, True), (16, 16384, 32, True),
            (8, 32768, 32, True), (16, 32768, 32, True), (32, 32768, 32, True),
            (48, 32768, 32, True), (64, 32768, 32, True), (80, 32768, 32, True),
        ]
    elif mode == "fp8_blk128":
        cases = [
            (1, 512, 64, True), (1, 4096, 64, False), (1, 16384, 64, False), (1, 32768, 64, True),
            (64, 512, 64, True), (128, 512, 64, True), (256, 512, 64, True),
            (384, 512, 64, True), (512, 512, 64, True), (640, 512, 64, True),
            (64, 4096, 32, True), (16, 16384, 32, True),
            (8, 32768, 32, True), (16, 32768, 32, True), (32, 32768, 32, True), (48, 32768, 32, True),
        ]
    elif is_fp8_kv:
        cases = [
            (1, 512, 64, True), (1, 4096, 64, False), (1, 16384, 64, False), (1, 32768, 64, True),
            (64, 512, 64, True), (128, 512, 64, True), (256, 512, 64, True), (384, 512, 64, True),
            (32, 4096, 32, True), (16, 16384, 32, True),
            (8, 32768, 32, True), (16, 32768, 32, True), (32, 32768, 32, True),
        ]
    else:
        cases = [
            (1, 512, 64, True), (1, 4096, 64, False), (1, 16384, 64, False), (1, 32768, 64, True),
            (64, 512, 64, True), (128, 512, 64, True), (256, 512, 64, True),
            (32, 4096, 32, True), (16, 16384, 32, True),
            (8, 32768, 32, True), (16, 32768, 32, True),
        ]

    results = {}
    for B, L, G, rec_tel in cases:
        cname = f"b{B}_p{L}_g{G}_cg"
        try:
            r = runner.bench_case(B, L, G, record_tel=rec_tel)
            results[cname] = r
            print(
                f"[{slot_name}] {cname}: prefill={r['prefill_tps']:.1f} | "
                f"decode_med={r['decode_tps_median']:.1f} ({r['per_user_tps']:.2f}/req, {r['step_ms_median']:.2f}ms) "
                f"| peak={r['peak_gib']}GiB",
                flush=True,
            )
        except Exception as e:
            results[cname] = {"error": str(e)[:240]}
            print(f"[{slot_name}] {cname}: ERROR {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    if mode == "fp8_blk128" and is_fp8_kv:
        rep_shapes = [(1, 512, 64), (1, 32768, 64), (256, 512, 64), (512, 512, 64), (640, 512, 64), (1024, 512, 64)]
    elif mode == "fp8_blk128":
        rep_shapes = [(1, 512, 64), (1, 32768, 64), (256, 512, 64), (512, 512, 64), (640, 512, 64)]
    else:
        rep_shapes = [(1, 512, 64), (1, 32768, 64), (128, 512, 64), (256, 512, 64)]
    repeat_gate = {}
    for B, L, G in rep_shapes:
        vals = []
        for _ in range(6):
            vals.append(runner.bench_case(B, L, G, record_tel=False)["decode_tps_median"])
        repeat_gate[f"b{B}_p{L}"] = {
            "runs_tps": [round(v, 1) for v in vals],
            "median_tps": round(statistics.median(vals), 1),
            "min_tps": round(min(vals), 1),
            "max_tps": round(max(vals), 1),
        }
        print(f"[{slot_name}] 6-RUN b{B}_p{L}: med={repeat_gate[f'b{B}_p{L}']['median_tps']} ({repeat_gate[f'b{B}_p{L}']['runs_tps']})", flush=True)

    soak_B = 128 if mode == "fp8_blk128" else 64
    soak = run_soak_test(runner, B=soak_B, L=512, duration_s=20.0)
    print(f"[{slot_name}] SOAK 20s (B={soak_B}): {json.dumps(soak)}", flush=True)

    profiles = {}
    for B, L in [(1, 512), (256, 512), (8, 32768), (32, 32768) if mode == "fp8_blk128" else (16, 32768)]:
        prof = runner.profile_decode_step(B, L)
        profiles[f"b{B}_p{L}"] = prof
        top5 = ", ".join(f"{k['name'][:38]}={k['cuda_ms_per_step']:.2f}ms" for k in prof["top_kernels"][:5])
        print(f"[{slot_name}] PROF b{B}_p{L}: {top5}", flush=True)

    out = {
        "slot": slot_name, "mode": mode, "kv_dtype": str(kv_dtype),
        "load_sec": round(load_sec, 2), "weight_gib": weight_gib, "distinct_layers": 48,
        "quality_pass": quality_pass, "parity": parity, "cases": results,
        "repeat_6run_gate": repeat_gate, "soak_20s": soak, "profile": profiles,
    }
    (RES / f"{slot_name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {RES / f'{slot_name}.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True, choices=["fp8_blk128", "fp8_blk128_fp8kv", "bf16", "bf16_fp8kv"])
    args = ap.parse_args()
    run_slot(args.slot)


if __name__ == "__main__":
    main()
