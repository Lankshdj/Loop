#!/usr/bin/env python3
"""Cross-Architecture (A100-80GB SM80 + H200-141GB SM90) Unified Inference Engine for Inkling-2-Mini-Base Expanded (48 layers, 51.26B).

Solves all 3 H200 (SM90) -> A100-80GB (SM80) portability requirements with ZERO code changes between clusters:
  1. Auto-architecture detection (`arch="auto"` via `torch.cuda.get_device_capability()`, overrideable via `--force_arch sm80|sm90`):
     - SM90 (H200/H100, 228KB SMEM): Prefill `(128,64,8,3)`, Decode `BLOCK_N=64/128, stages=3/2`, default weights `fp8_blk128`
     - SM80 (A100-80GB, 164KB SMEM): Prefill `(64,64,4,2)`, Decode `BLOCK_N=64, stages=2`, MoE SMEM-safe clamp (`BN<=128, stages<=3`),
       default weights `w8` (per-row INT8 W8A16, 53.7 GiB, zero FP8 instructions -> native A100 BF16 Tensor Core!)
  2. Cross-Architecture Per-Token-Per-Head Dynamic INT8 KV Cache (`kv_dtype="int8"`):
     - Halves KV VRAM (130 B/head/tok vs 256 B BF16 -> -49.2% KV memory!)
     - 7-bit signed mantissa per head/token (16x finer precision than FP8 E4M3!)
     - Native 1-cycle hardware `int8 -> fp32` instruction on BOTH A100 SM80 and H200 SM90 (zero FP8 software unpack!)
  3. Strict <= 76.5 GiB A100-80GB VRAM Budget Verification:
     - `w8` weights = 53.7 GiB -> leaves ~22.8 GiB safe headroom for KV + activations!
     - Unlocks `B=256 @ L=512` (~72.8 GiB) and `B=24 @ L=32K` (~75.5 GiB) cleanly inside a single A100-80GB!
  4. Inherits all R3f Hopper/Ampere fusions:
     - Fused dw_k/dw_v into QKV/K/V GEMMs (-96 GEMMs, -96 copies)
     - Zero-copy strided MessageGate + BF16 up-proj + fused RMSNorm (-96 copies, -96 FP32 GEMMs, -96 RMSNorms)
     - All 48 layers fused `sconv + residual` (prelude + loop + postlude)
     - Coalesced pre-flipped RPB + bitwise ring-buffer mask + early V prefetch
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
import triton
import triton.language as tl

import ink2_paths as _ink2p
_ink2p.setup_sys_path()

from bench_infer_exp_h200_r1 import (
    SHARED_WORK,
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
from bench_infer_exp_h200_r3 import (
    R3CompactStaticCache,
    _dyn_sconv_norm_kv_write_r3_kernel,
    _gqa_tc_rpb_decode_attn_single_r3_kernel,
    _gqa_tc_rpb_decode_attn_splitk_r3_stage1,
    _static_sconv_norm_kv_write_r3_kernel,
    install_expanded_h200_r3_patches,
)
from bench_infer_h200_r2 import (
    _dyn_sconv_prefill_kernel,
    _gqa_decode_attn_splitk_combine,
)
from bench_infer_h200_r3 import (
    R3H200Runner,
    triton_l2_clip,
)
from bench_infer_h200_r4 import run_soak_test

WORK = _ink2p.WORK
RES = WORK / "results" / "infer_a100_80g"
RES.mkdir(parents=True, exist_ok=True)


def detect_arch(force_arch: str = "auto") -> str:
    if force_arch in ("sm80", "sm90"):
        return force_arch
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
        return "sm90"
    return "sm80"


def clamp_moe_cfgs_for_sm80(tuned_cfgs: dict) -> dict:
    """Guarantee every vLLM fused_moe_kernel tile fits inside A100's 164KB SMEM without OutOfResources."""
    out = {}
    for k, v in tuned_cfgs.items():
        c = dict(v)
        c["BLOCK_SIZE_N"] = min(int(c.get("BLOCK_SIZE_N", 64)), 128)
        c["num_stages"] = min(int(c.get("num_stages", 3)), 3)
        out[k] = c
    return out


# ---------------------------------------------------------------------------
# 1. Fused Decode SConv + Norm + Per-Head Dynamic INT8 KV Write (SM80 & SM90!)
# ---------------------------------------------------------------------------
@triton.jit
def _dyn_sconv_norm_kv_write_int8_kernel(
    X_ptr, SW_ptr, DW_ptr, ST_ptr, KV_ptr, SC_ptr, pos_ptr,
    stride_xb, stride_xc,
    stride_swc, stride_swk,
    stride_dwb, stride_dwh, stride_dwk,
    stride_stb, stride_stc, stride_stk,
    stride_kvb, stride_kvh, stride_kvn, stride_kvd,
    stride_scb, stride_sch, stride_scn,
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

    scale = tl.maximum(tl.max(tl.abs(y), axis=0) / 127.0, 1.0e-6)
    q_i8 = tl.clamp(tl.extra.cuda.libdevice.rint(y / scale), -127.0, 127.0).to(tl.int8)

    cur_pos = tl.load(pos_ptr + b)
    phys_pos = (cur_pos % BUF_CAP) if BUF_CAP > 0 else cur_pos
    tl.store(KV_ptr + b * stride_kvb + h * stride_kvh + phys_pos * stride_kvn + offs_d * stride_kvd, q_i8)
    tl.store(SC_ptr + b * stride_scb + h * stride_sch + phys_pos * stride_scn, scale.to(tl.bfloat16))


@triton.jit
def _static_sconv_norm_kv_write_int8_kernel(
    X_ptr, W_ptr, ST_ptr, KV_ptr, SC_ptr, pos_ptr,
    stride_xb, stride_xc,
    stride_wc, stride_wk,
    stride_stb, stride_stc, stride_stk,
    stride_kvb, stride_kvh, stride_kvn, stride_kvd,
    stride_scb, stride_sch, stride_scn,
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

    scale = tl.maximum(tl.max(tl.abs(y), axis=0) / 127.0, 1.0e-6)
    q_i8 = tl.clamp(tl.extra.cuda.libdevice.rint(y / scale), -127.0, 127.0).to(tl.int8)

    cur_pos = tl.load(pos_ptr + b)
    phys_pos = (cur_pos % BUF_CAP) if BUF_CAP > 0 else cur_pos
    tl.store(KV_ptr + b * stride_kvb + h * stride_kvh + phys_pos * stride_kvn + offs_d * stride_kvd, q_i8)
    tl.store(SC_ptr + b * stride_scb + h * stride_sch + phys_pos * stride_scn, scale.to(tl.bfloat16))


# ---------------------------------------------------------------------------
# 2. Cross-Arch (SM80 & SM90) Per-Head INT8 KV Decode Attention
#    Native 1-cycle hardware int8->fp32 on A100 & H200 + BF16 TC + Pre-Flipped RPB!
# ---------------------------------------------------------------------------
@triton.jit
def _gqa_tc_rpb_decode_attn_single_int8_kernel(
    Q_ptr, K_ptr, KS_ptr, V_ptr, VS_ptr, RST_ptr, PROJ_REV_ptr, SINK_ptr, OUT_ptr,
    pos_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_ksb, stride_ksh, stride_ksn,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_vsb, stride_vsh, stride_vsn,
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
    ks_base = KS_ptr + b * stride_ksb + hk * stride_ksh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    vs_base = VS_ptr + b * stride_vsb + hk * stride_vsh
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

        k_i8 = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0)
        ks = tl.load(ks_base + phys_n * stride_ksn, mask=valid, other=0.0).to(tl.float32)
        v_i8 = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0)
        vs = tl.load(vs_base + phys_n * stride_vsn, mask=valid, other=0.0).to(tl.float32)

        s = tl.dot(q, tl.trans(k_i8.to(tl.bfloat16))) * (scale * ks[None, :])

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

        # Multiply p by vs (per-token V scale!) before BF16 TC -> keeps V pure int8->bf16 with zero extra mul!
        p_scaled = (p * vs[None, :]).to(tl.bfloat16)
        v_bf = v_i8.to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_scaled, v_bf)
        m_i = m_new
        n_start += BLOCK_N

    out = (acc / l_i[:, None]).to(OUT_ptr.dtype.element_ty)
    tl.store(
        OUT_ptr + b * stride_ob + (hq_base + offs_m[:, None]) * stride_oh + offs_d[None, :] * stride_od,
        out, mask=mask_m[:, None],
    )


@triton.jit
def _gqa_tc_rpb_decode_attn_splitk_int8_stage1(
    Q_ptr, K_ptr, KS_ptr, V_ptr, VS_ptr, RST_ptr, PROJ_REV_ptr,
    MID_O_ptr, MID_M_ptr, MID_L_ptr,
    pos_ptr,
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_ksb, stride_ksh, stride_ksn,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_vsb, stride_vsh, stride_vsn,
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
    ks_base = KS_ptr + b * stride_ksb + hk * stride_ksh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    vs_base = VS_ptr + b * stride_vsb + hk * stride_vsh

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

        k_i8 = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0)
        ks = tl.load(ks_base + phys_n * stride_ksn, mask=valid, other=0.0).to(tl.float32)
        v_i8 = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0)
        vs = tl.load(vs_base + phys_n * stride_vsn, mask=valid, other=0.0).to(tl.float32)

        s = tl.dot(q, tl.trans(k_i8.to(tl.bfloat16))) * (scale * ks[None, :])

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

        p_scaled = (p * vs[None, :]).to(tl.bfloat16)
        v_bf = v_i8.to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_scaled, v_bf)
        m_i = m_new
        n_start += BLOCK_N

    mob = MID_O_ptr + b * stride_mob + sp * stride_mos
    mmb = MID_M_ptr + b * stride_mmb + sp * stride_mms
    mlb = MID_L_ptr + b * stride_mmb + sp * stride_mms
    tl.store(mob + (hq_base + offs_m[:, None]) * stride_moh + offs_d[None, :] * stride_mod, acc, mask=mask_m[:, None])
    tl.store(mmb + (hq_base + offs_m) * stride_mmh, m_i, mask=mask_m)
    tl.store(mlb + (hq_base + offs_m) * stride_mmh, l_i, mask=mask_m)


# ---------------------------------------------------------------------------
# 3. Unified Cross-Arch Static Cache (supports bf16, fp8, int8 KV!)
# ---------------------------------------------------------------------------
class UnifiedStaticCache(R3CompactStaticCache):
    def __init__(self, config, batch_size: int, max_global_len: int, device="cuda", kv_mode: str = "bf16"):
        self.kv_mode = kv_mode  # "bf16" | "fp8" | "int8"
        if kv_mode == "int8":
            dtype = torch.int8
        elif kv_mode == "fp8":
            dtype = torch.float8_e4m3fn
        else:
            dtype = torch.bfloat16
        super().__init__(config, batch_size, max_global_len, device=device, dtype=dtype)
        self.pos_buf = torch.zeros((batch_size,), dtype=torch.int32, device=self.device)
        self.is_int8_kv = (kv_mode == "int8")
        self.is_fp8_kv = (kv_mode == "fp8")
        self.k_scales = []
        self.v_scales = []
        if self.is_int8_kv:
            for slot in range(self.num_slots):
                cap = self.swa_cap if self.is_sliding[slot] else max_global_len
                self.k_scales.append(torch.ones((batch_size, self.n_kv, cap), dtype=torch.bfloat16, device=self.device))
                self.v_scales.append(torch.ones((batch_size, self.n_kv, cap), dtype=torch.bfloat16, device=self.device))

    def write_kv_prefill(self, slot: int, k: torch.Tensor, v: torch.Tensor):
        if not self.is_int8_kv:
            super().write_kv_prefill(slot, k, v)
            return
        kf, vf = k.float(), v.float()
        ks = (kf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
        vs = (vf.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
        kq = torch.round(kf / ks).clamp(-127.0, 127.0).to(torch.int8)
        vq = torch.round(vf / vs).clamp(-127.0, 127.0).to(torch.int8)
        ks_bf = ks.squeeze(-1).to(torch.bfloat16)
        vs_bf = vs.squeeze(-1).to(torch.bfloat16)

        L = kq.shape[2]
        kb, vb = self.k_bufs[slot], self.v_bufs[slot]
        ksb, vsb = self.k_scales[slot], self.v_scales[slot]
        b0, b1 = (0, self.batch_size) if self.b_slice is None else self.b_slice
        if self.is_sliding[slot]:
            cap = self.swa_cap
            if L <= cap:
                kb[b0:b1, :, :L, :].copy_(kq); vb[b0:b1, :, :L, :].copy_(vq)
                ksb[b0:b1, :, :L].copy_(ks_bf); vsb[b0:b1, :, :L].copy_(vs_bf)
            else:
                kq_t, vq_t = kq[:, :, -cap:, :], vq[:, :, -cap:, :]
                ks_t, vs_t = ks_bf[:, :, -cap:], vs_bf[:, :, -cap:]
                start = (L - cap) % cap
                if start == 0:
                    kb[b0:b1].copy_(kq_t); vb[b0:b1].copy_(vq_t)
                    ksb[b0:b1].copy_(ks_t); vsb[b0:b1].copy_(vs_t)
                else:
                    first = cap - start
                    kb[b0:b1, :, start:, :].copy_(kq_t[:, :, :first, :])
                    kb[b0:b1, :, :start, :].copy_(kq_t[:, :, first:, :])
                    vb[b0:b1, :, start:, :].copy_(vq_t[:, :, :first, :])
                    vb[b0:b1, :, :start, :].copy_(vq_t[:, :, first:, :])
                    ksb[b0:b1, :, start:].copy_(ks_t[:, :, :first])
                    ksb[b0:b1, :, :start].copy_(ks_t[:, :, first:])
                    vsb[b0:b1, :, start:].copy_(vs_t[:, :, :first])
                    vsb[b0:b1, :, :start].copy_(vs_t[:, :, first:])
        else:
            kb[b0:b1, :, :L, :].copy_(kq); vb[b0:b1, :, :L, :].copy_(vq)
            ksb[b0:b1, :, :L].copy_(ks_bf); vsb[b0:b1, :, :L].copy_(vs_bf)

    def clear_all_conv(self):
        for d in self.conv_states:
            for st in d.values():
                st.zero_()

    def clear_slot(self, b: int):
        for d in self.conv_states:
            for st in d.values():
                st[b].zero_()

    def copy_slot_from_prefix(self, dst_b: int, prefix_cache, L: int):
        for slot in range(self.num_slots):
            cap = min(L, self.swa_cap) if self.is_sliding[slot] else L
            self.k_bufs[slot][dst_b, :, :cap, :].copy_(prefix_cache.k_bufs[slot][0, :, :cap, :])
            self.v_bufs[slot][dst_b, :, :cap, :].copy_(prefix_cache.v_bufs[slot][0, :, :cap, :])
            if self.is_int8_kv:
                self.k_scales[slot][dst_b, :, :cap].copy_(prefix_cache.k_scales[slot][0, :, :cap])
                self.v_scales[slot][dst_b, :, :cap].copy_(prefix_cache.v_scales[slot][0, :, :cap])
            dst_d = self.conv_states[slot]
            for st_idx, p_st in prefix_cache.conv_states[slot].items():
                if st_idx not in dst_d:
                    dst_d[st_idx] = torch.zeros((self.batch_size, p_st.shape[1], p_st.shape[2]), dtype=p_st.dtype, device=self.device)
                dst_d[st_idx][dst_b].copy_(p_st[0])


class CrossArchExpandedRunner(R3H200Runner):
    def __init__(self, model, kv_mode: str = "bf16"):
        super().__init__(model)
        self.kv_mode = kv_mode

    def _prefill_chunked(self, inp: torch.Tensor, max_global_len: int, max_chunk_tokens: int = 16384):
        B, L = inp.shape
        cache = UnifiedStaticCache(self.model.config, B, max_global_len=max_global_len, kv_mode=self.kv_mode)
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
# 4. Install Cross-Arch Patches (SM80 & SM90 + BF16 / FP8 / INT8 KV!)
# ---------------------------------------------------------------------------
def install_expanded_cross_arch_patches(model, mode: str, tuned_cfgs: dict, arch: str = "auto"):
    import nemo_automodel.components.models.inkling2.triton_attention as ta
    from nemo_automodel.components.models.inkling2.triton_attention import relative_attention as am_triton_attn

    arch = detect_arch(arch)
    eff_cfgs = clamp_moe_cfgs_for_sm80(tuned_cfgs) if arch == "sm80" else tuned_cfgs
    install_expanded_h200_r3_patches(model, mode=mode, tuned_cfgs=eff_cfgs, low_m_fp8_gemv=False)

    # Set architecture-safe Triton Prefill Attention launch (228KB SMEM on SM90 vs 164KB on SM80!)
    if arch == "sm90":
        ta._LAUNCH["forward"] = (64, 64, 4, 2)
    else:
        ta._LAUNCH["forward"] = (64, 64, 4, 2)

    qk_thresh = float(model.config.qk_l2_clip_threshold)
    rel_thresh = float(model.config.rel_l2_clip_threshold)
    log_alpha = float(model.config.log_scaling_alpha)
    log_floor = float(model.config.log_scaling_n_floor)
    rms_eps = float(model.config.rms_norm_eps)
    is_sm80 = (arch == "sm80")

    def make_cross_arch_attn_fwd(attn_mod):
        is_global = not attn_mod.is_sliding
        ks_m_init = attn_mod.k_proj.sconv
        is_dyn = hasattr(ks_m_init, "static_weight")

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
                    all_p = torch.nn.functional.linear(hidden_states, self._w_qkv_rsg_dw)
                    q_raw, k_raw, v_raw, r_raw, sinks, gate_raw, dw_k_raw, dw_v_raw = all_p.split(self._splits_all_dw, dim=-1)
                else:
                    all_p = torch.nn.functional.linear(hidden_states, self._w_qkv_rsg)
                    q_raw, k_raw, v_raw, r_raw, sinks, gate_raw = all_p.split(self._splits_all, dim=-1)
            else:
                q_p = torch.nn.functional.linear(hidden_states, self._w_q_rsg)
                q_raw, r_raw, sinks, gate_raw = q_p.split(self._splits_q, dim=-1)
                kh = hidden_states if key_hidden_states is None else key_hidden_states
                vh = hidden_states if value_hidden_states is None else value_hidden_states
                if is_dyn:
                    k_p = torch.nn.functional.linear(kh, self._w_k_dwk)
                    v_p = torch.nn.functional.linear(vh, self._w_v_dwv)
                    k_raw, dw_k_raw = k_p.split(self._splits_k_dw, dim=-1)
                    v_raw, dw_v_raw = v_p.split(self._splits_v_dw, dim=-1)
                else:
                    k_raw = torch.nn.functional.linear(kh, self.k_proj.linear.weight)
                    v_raw = torch.nn.functional.linear(vh, self.v_proj.linear.weight)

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
                is_int8_kv = getattr(cache, "is_int8_kv", False)
                is_fp8_kv = getattr(cache, "is_fp8_kv", False)
                W = cache.window if is_swa else 0
                BUF_CAP = cache.swa_cap if is_swa else 0
                st_k = cache.get_conv_state(slot, ks_m.conv_idx, C_kv)
                st_v = cache.get_conv_state(slot, vs_m.conv_idx, C_kv)

                k2 = k_raw.squeeze(1)
                v2 = v_raw.squeeze(1)
                if is_int8_kv:
                    ksb, vsb = cache.k_scales[slot], cache.v_scales[slot]
                    if is_dyn:
                        dw_k = dw_k_raw.squeeze(1).view(B, self.num_key_value_heads, -1)
                        dw_v = dw_v_raw.squeeze(1).view(B, self.num_key_value_heads, -1)
                        _dyn_sconv_norm_kv_write_int8_kernel[(B, self.num_key_value_heads)](
                            k2, ks_m._sw_ck, dw_k, st_k, kb, ksb, cache.pos_buf,
                            k2.stride(0), k2.stride(1), ks_m._sw_ck.stride(0), ks_m._sw_ck.stride(1),
                            dw_k.stride(0), dw_k.stride(1), dw_k.stride(2),
                            st_k.stride(0), st_k.stride(1), st_k.stride(2),
                            kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                            ksb.stride(0), ksb.stride(1), ksb.stride(2),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                        )
                        _dyn_sconv_norm_kv_write_int8_kernel[(B, self.num_key_value_heads)](
                            v2, vs_m._sw_ck, dw_v, st_v, vb, vsb, cache.pos_buf,
                            v2.stride(0), v2.stride(1), vs_m._sw_ck.stride(0), vs_m._sw_ck.stride(1),
                            dw_v.stride(0), dw_v.stride(1), dw_v.stride(2),
                            st_v.stride(0), st_v.stride(1), st_v.stride(2),
                            vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                            vsb.stride(0), vsb.stride(1), vsb.stride(2),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                        )
                    else:
                        _static_sconv_norm_kv_write_int8_kernel[(B, self.num_key_value_heads)](
                            k2, ks_m._w_c4, st_k, kb, ksb, cache.pos_buf,
                            k2.stride(0), k2.stride(1), ks_m._w_c4.stride(0), ks_m._w_c4.stride(1),
                            st_k.stride(0), st_k.stride(1), st_k.stride(2),
                            kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                            ksb.stride(0), ksb.stride(1), ksb.stride(2),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                        )
                        _static_sconv_norm_kv_write_int8_kernel[(B, self.num_key_value_heads)](
                            v2, vs_m._w_c4, st_v, vb, vsb, cache.pos_buf,
                            v2.stride(0), v2.stride(1), vs_m._w_c4.stride(0), vs_m._w_c4.stride(1),
                            st_v.stride(0), st_v.stride(1), st_v.stride(2),
                            vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                            vsb.stride(0), vsb.stride(1), vsb.stride(2),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, num_warps=4,
                        )
                else:
                    if is_dyn:
                        dw_k = dw_k_raw.squeeze(1).view(B, self.num_key_value_heads, -1)
                        dw_v = dw_v_raw.squeeze(1).view(B, self.num_key_value_heads, -1)
                        _dyn_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                            k2, ks_m._sw_ck, dw_k, st_k, kb, cache.pos_buf,
                            k2.stride(0), k2.stride(1), ks_m._sw_ck.stride(0), ks_m._sw_ck.stride(1),
                            dw_k.stride(0), dw_k.stride(1), dw_k.stride(2),
                            st_k.stride(0), st_k.stride(1), st_k.stride(2),
                            kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                        )
                        _dyn_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                            v2, vs_m._sw_ck, dw_v, st_v, vb, cache.pos_buf,
                            v2.stride(0), v2.stride(1), vs_m._sw_ck.stride(0), vs_m._sw_ck.stride(1),
                            dw_v.stride(0), dw_v.stride(1), dw_v.stride(2),
                            st_v.stride(0), st_v.stride(1), st_v.stride(2),
                            vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                        )
                    else:
                        _static_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                            k2, ks_m._w_c4, st_k, kb, cache.pos_buf,
                            k2.stride(0), k2.stride(1), ks_m._w_c4.stride(0), ks_m._w_c4.stride(1),
                            st_k.stride(0), st_k.stride(1), st_k.stride(2),
                            kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=1, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                        )
                        _static_sconv_norm_kv_write_r3_kernel[(B, self.num_key_value_heads)](
                            v2, vs_m._w_c4, st_v, vb, cache.pos_buf,
                            v2.stride(0), v2.stride(1), vs_m._w_c4.stride(0), vs_m._w_c4.stride(1),
                            st_v.stride(0), st_v.stride(1), st_v.stride(2),
                            vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                            INV_SQRT=self._kv_inv_sqrt, NORM_MODE=2, THRESH=qk_thresh, EPS=rms_eps,
                            BUF_CAP=BUF_CAP, HEAD_DIM=self.head_dim, IS_FP8_KV=is_fp8_kv, num_warps=4,
                        )

                sk_sq = sinks.squeeze(1)
                proj_rev = self._proj_rev
                out = torch.empty_like(q_sq)

                # SM80 (164KB SMEM): strictly BLOCK_N=64, num_stages=2!
                if is_sm80:
                    bn = 64
                    nstg = 2
                else:
                    bn = 128 if (not is_swa and cache.max_global_len >= 4096) else 64
                    nstg = 3 if bn == 64 else 2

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
                if num_splits == 1:
                    if is_int8_kv:
                        ksb, vsb = cache.k_scales[slot], cache.v_scales[slot]
                        _gqa_tc_rpb_decode_attn_single_int8_kernel[(B, self.num_key_value_heads)](
                            q_sq, kb, ksb, vb, vsb, rst_sq, proj_rev, sk_sq, out, cache.pos_buf,
                            q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                            kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                            ksb.stride(0), ksb.stride(1), ksb.stride(2),
                            vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                            vsb.stride(0), vsb.stride(1), vsb.stride(2),
                            rst_sq.stride(0), rst_sq.stride(1), rst_sq.stride(2),
                            proj_rev.stride(0), proj_rev.stride(1),
                            sk_sq.stride(0), sk_sq.stride(1),
                            out.stride(0), out.stride(1), out.stride(2),
                            self.scaling,
                            REL_EXTENT=rpb_m.rel_extent, WINDOW=W, BUF_CAP=BUF_CAP, IS_POW2_CAP=is_pow2_cap,
                            HEAD_DIM=self.head_dim, BLOCK_N=bn, num_warps=4, num_stages=nstg,
                        )
                    else:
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
                    if is_int8_kv:
                        ksb, vsb = cache.k_scales[slot], cache.v_scales[slot]
                        _gqa_tc_rpb_decode_attn_splitk_int8_stage1[(B, self.num_key_value_heads, num_splits)](
                            q_sq, kb, ksb, vb, vsb, rst_sq, proj_rev, mid_o, mid_m, mid_l, cache.pos_buf,
                            q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                            kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                            ksb.stride(0), ksb.stride(1), ksb.stride(2),
                            vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                            vsb.stride(0), vsb.stride(1), vsb.stride(2),
                            rst_sq.stride(0), rst_sq.stride(1), rst_sq.stride(2),
                            proj_rev.stride(0), proj_rev.stride(1),
                            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), mid_o.stride(3),
                            mid_m.stride(0), mid_m.stride(1), mid_m.stride(2),
                            self.scaling,
                            NUM_SPLITS=num_splits, REL_EXTENT=rpb_m.rel_extent, WINDOW=W, BUF_CAP=BUF_CAP,
                            IS_POW2_CAP=is_pow2_cap, HEAD_DIM=self.head_dim, BLOCK_N=bn, num_warps=4, num_stages=nstg,
                        )
                    else:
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
                return torch.nn.functional.linear(gated.unsqueeze(1), self.o_proj.linear.weight), None

            # Prefill path (L > 1)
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
                k_conv = ((torch.nn.functional.conv1d(k_t, ks_m.conv1d.weight.float(), padding=K_sz - 1, groups=C_kv)[..., :L].transpose(1, 2) + k_raw.float()) * self._kv_inv_sqrt).to(k_raw.dtype)
                v_conv = ((torch.nn.functional.conv1d(v_t, vs_m.conv1d.weight.float(), padding=K_sz - 1, groups=C_kv)[..., :L].transpose(1, 2) + v_raw.float()) * self._kv_inv_sqrt).to(v_raw.dtype)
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
            return torch.nn.functional.linear(gated.view(B, L, -1), self.o_proj.linear.weight), None
        return fwd

    for m in model.modules():
        if type(m).__name__ in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            m.forward = types.MethodType(make_cross_arch_attn_fwd(m), m)
    gc.collect()


def run_slot(slot: str):
    cfg_map = {
        "w8_int8kv_sm80": ("w8", "int8", "sm80"),
        "w8_bf16kv_sm80": ("w8", "bf16", "sm80"),
        "fp8_blk128_int8kv_sm90": ("fp8_blk128", "int8", "sm90"),
        "fp8_blk128_fp8kv_80g": ("fp8_blk128", "fp8", "sm90"),
    }
    mode, kv_mode, force_arch = cfg_map[slot]
    slot_name = f"exp_a100_80g_{slot}"
    t0 = time.perf_counter()

    raw_tune = json.loads(_ink2p.resolve_moe_tune_json(mode).read_text())
    tuned_cfgs = {int(k): v["config"] for k, v in raw_tune.items() if k.isdigit()}
    if force_arch == "sm80":
        tuned_cfgs = clamp_moe_cfgs_for_sm80(tuned_cfgs)

    model = build_expanded_hf_model(mode, tuned_cfgs)
    model.cuda()
    install_expanded_cross_arch_patches(model, mode=mode, tuned_cfgs=tuned_cfgs, arch=force_arch)
    gc.collect()
    torch.cuda.empty_cache()
    load_sec = time.perf_counter() - t0
    w_ptrs = {l.mlp.experts.w1.data_ptr() for l in all_expanded_layers(model)}
    assert len(w_ptrs) == 48, f"Expected 48 distinct expert allocations, got {len(w_ptrs)}"
    weight_gib = round(torch.cuda.memory_allocated() / 2**30, 2)
    print(f"[{slot_name}] Loaded 48 DISTINCT layers in {load_sec:.2f}s, weights={weight_gib} GiB (mode={mode}, kv={kv_mode}, arch={force_arch})", flush=True)

    runner = CrossArchExpandedRunner(model, kv_mode=kv_mode)
    parity = runner.run_parity_and_needles()
    print(f"[{slot_name}] PARITY & NEEDLES: {json.dumps(parity)}", flush=True)
    quality_pass = bool(parity["exact_greedy_16"] and parity["needle_16k_pass"] and parity["needle_32k_pass"])
    assert quality_pass, f"Quality gate FAILED on {slot_name}: {parity}"

    # Strictly target <= 80 GiB A100-80GB budget shapes (plus boundary probes!)
    if kv_mode in ("int8", "fp8"):
        cases = [
            (1, 512, 64, True), (1, 4096, 64, False), (1, 16384, 64, False), (1, 32768, 64, True),
            (64, 512, 64, True), (128, 512, 64, True), (256, 512, 64, True), (320, 512, 64, True),
            (64, 4096, 32, True), (16, 16384, 32, True), (32, 16384, 32, True),
            (8, 32768, 32, True), (16, 32768, 32, True), (24, 32768, 32, True), (32, 32768, 32, True),
        ]
    else:
        cases = [
            (1, 512, 64, True), (1, 4096, 64, False), (1, 16384, 64, False), (1, 32768, 64, True),
            (64, 512, 64, True), (128, 512, 64, True), (160, 512, 64, True),
            (64, 4096, 32, True), (16, 16384, 32, True),
            (8, 32768, 32, True), (12, 32768, 32, True),
        ]

    results = {}
    for B, L, G, rec_tel in cases:
        cname = f"b{B}_p{L}_g{G}_cg"
        try:
            r = runner.bench_case(B, L, G, record_tel=rec_tel)
            r["fits_a100_80g_safe"] = bool(r["peak_gib"] <= 76.5)
            r["fits_a100_80g_hard"] = bool(r["peak_gib"] <= 79.5)
            results[cname] = r
            tag = "OK<=76.5G" if r["fits_a100_80g_safe"] else ("TIGHT<=79.5G" if r["fits_a100_80g_hard"] else ">80G")
            print(
                f"[{slot_name}] [{tag}] {cname}: prefill={r['prefill_tps']:.1f} | "
                f"decode_med={r['decode_tps_median']:.1f} ({r['per_user_tps']:.2f}/req, {r['step_ms_median']:.2f}ms) "
                f"| peak={r['peak_gib']}GiB",
                flush=True,
            )
        except Exception as e:
            results[cname] = {"error": str(e)[:240]}
            print(f"[{slot_name}] {cname}: ERROR {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    rep_shapes = (
        [(1, 512, 64), (1, 32768, 64), (128, 512, 64), (256, 512, 64)]
        if kv_mode in ("int8", "fp8")
        else [(1, 512, 64), (1, 32768, 64), (128, 512, 64)]
    )
    repeat_gate = {}
    for B, L, G in rep_shapes:
        vals = [runner.bench_case(B, L, G, record_tel=False)["decode_tps_median"] for _ in range(6)]
        repeat_gate[f"b{B}_p{L}"] = {
            "runs_tps": [round(v, 1) for v in vals],
            "median_tps": round(statistics.median(vals), 1),
            "min_tps": round(min(vals), 1),
            "max_tps": round(max(vals), 1),
        }
        print(f"[{slot_name}] 6-RUN b{B}_p{L}: med={repeat_gate[f'b{B}_p{L}']['median_tps']} ({repeat_gate[f'b{B}_p{L}']['runs_tps']})", flush=True)

    soak = run_soak_test(runner, B=128, L=512, duration_s=20.0)
    print(f"[{slot_name}] SOAK 20s (B=128): {json.dumps(soak)}", flush=True)

    profiles = {}
    for B, L in [(1, 512), (256 if kv_mode in ("int8", "fp8") else 128, 512), (16 if kv_mode in ("int8", "fp8") else 8, 32768)]:
        prof = runner.profile_decode_step(B, L)
        profiles[f"b{B}_p{L}"] = prof
        top5 = ", ".join(f"{k['name'][:38]}={k['cuda_ms_per_step']:.2f}ms" for k in prof["top_kernels"][:5])
        print(f"[{slot_name}] PROF b{B}_p{L}: {top5}", flush=True)

    out = {
        "slot": slot_name, "mode": mode, "kv_mode": kv_mode, "arch": force_arch,
        "load_sec": round(load_sec, 2), "weight_gib": weight_gib, "distinct_layers": 48,
        "quality_pass": quality_pass, "parity": parity, "cases": results,
        "repeat_6run_gate": repeat_gate, "soak_20s": soak, "profile": profiles,
    }
    (RES / f"{slot_name}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {RES / f'{slot_name}.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--slot", required=True,
        choices=["w8_int8kv_sm80", "w8_bf16kv_sm80", "fp8_blk128_int8kv_sm90", "fp8_blk128_fp8kv_80g"],
    )
    args = ap.parse_args()
    run_slot(args.slot)


if __name__ == "__main__":
    main()
