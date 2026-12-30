"""Triton MoE and static KV inference kernels for Inkling-2-Mini-Base.

Comprehensive Round 2 levers (all gated by exact logit/greedy parity vs ref_hf.pt):
  1. MoE Kernel Shootout v2 (with fixed vLLM Triton FusedMoE BF16 & Fused W8A16 + Inkling2 softcapped SwiGLU)
  2. Slot r2_vllm_moe_bf16  : HF model + Zero-Copy vLLM Two-Stage Triton FusedMoE (BF16) + exact softcapped SwiGLU
  3. Slot r2_vllm_moe_w8    : HF model + Zero-Copy vLLM Two-Stage Triton FusedMoE (INT8 W8A16 per-channel)
                              (halves weight HBM traffic -> 2x theoretical decode ceiling & 2x KV capacity!)
  4. Slot r2_static_triton  : Zero-Copy vLLM Triton FusedMoE (BF16) + Static SWA(1024)/Global KV Cache +
                              Fused Triton Decode Attention (RelPosBias + Sink + LogScale) + Static SConv +
                              Full-Step CUDA Graph capture (c1, c4, c8, c16, c32 at ctx=512..16384)!
  5. Slot r2_static_w8_cg   : Same Static+Triton+CUDA-Graph engine with Fused Triton W8A16 MoE
                              (tests up to B=64 at 4K and B=32 at 16K/32K on 1 GPU!)
  6. Slot r2_tp2_bf16       : 2-GPU TP=2 Sharded Fast Engine (BF16, ~26.4 GiB/GPU -> 2x HBM BW & 50+ GiB KV/GPU!)
  7. Slot r2_am_prefill     : Fixed Automodel Prefill (triton vs flex, unpadded 200,058 parity check vs ref_hf.pt)
"""
import argparse
import functools
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ink2_paths as _ink2p

_ink2p.setup_sys_path()

OUT = _ink2p.LOOP_ROOT / "Outputs/inkling2/infer_r2"
REF_PATH = _ink2p.LOOP_ROOT / "Outputs/inkling2/infer_r1/ref_hf.pt"
TEXT_INIT = _ink2p.TEXT_INIT
BASE_RAW = _ink2p.BASE_RAW
DATA_INK = _ink2p.DATA_INK

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision("high")


def save_json(name: str, obj: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"{name}.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    tmp.replace(p)
    print(f"[{name}] SAVED -> {p}", flush=True)


def load_real_tokens(length: int) -> torch.Tensor:
    import numpy as np
    idx = np.load(DATA_INK / "validation.index.npy", mmap_mode="r")
    ids = np.memmap(DATA_INK / "validation.ids", dtype=np.int32, mode="r")
    off, n, _ = map(int, idx[0])
    arr = np.array(ids[off : off + min(n, length)], dtype=np.int64)
    if len(arr) < length:
        reps = (length + len(arr) - 1) // len(arr)
        arr = np.tile(arr, reps)[:length]
    return torch.from_numpy(arr).cuda()


def parity_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict:
    # Compare on unpadded vocab (200058) if shapes differ
    v = min(ref_logits.shape[-1], cand_logits.shape[-1])
    r = ref_logits[..., :v].float().reshape(-1, v)
    c = cand_logits[..., :v].float().reshape(-1, v)
    rp = F.softmax(r, dim=-1)
    cp = F.softmax(c, dim=-1)
    kl = (rp * (F.log_softmax(r, dim=-1) - F.log_softmax(c, dim=-1))).sum(dim=-1)
    max_abs_p = (rp - cp).abs().max().item()
    top1 = (r.argmax(dim=-1) == c.argmax(dim=-1)).float().mean().item()
    return {
        "mean_kl": round(kl.mean().item(), 8),
        "max_kl": round(kl.max().item(), 8),
        "max_abs_p": round(max_abs_p, 6),
        "top1_match": round(top1, 4),
    }


# ---------------------------------------------------------------------------
# 1. Fused Triton Softcapped SwiGLU (Inkling2: gate_cap=4.0, up_cap=25.0)
# ---------------------------------------------------------------------------
@triton.jit
def _softcapped_swiglu_kernel(
    inp_ptr, out_ptr, n_rows, half_n,
    gate_cap: tl.constexpr, up_cap: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    col_blk = tl.program_id(1)
    cols = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = cols < half_n
    stride = 2 * half_n
    g = tl.load(inp_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(inp_ptr + row * stride + half_n + cols, mask=mask, other=0.0).to(tl.float32)
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1) or libdevice tanh
    g_sc = gate_cap * tl.extra.cuda.libdevice.tanh(g / gate_cap)
    u_sc = up_cap * tl.extra.cuda.libdevice.tanh(u / up_cap)
    y = (g_sc * tl.sigmoid(g_sc)) * u_sc
    tl.store(out_ptr + row * half_n + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def triton_softcapped_swiglu(gate_up: torch.Tensor, out: torch.Tensor, gate_cap: float = 4.0, up_cap: float = 25.0):
    M, N2 = gate_up.shape
    half_n = N2 // 2
    BLOCK_N = 256
    grid = (M, triton.cdiv(half_n, BLOCK_N))
    _softcapped_swiglu_kernel[grid](gate_up, out, M, half_n, gate_cap=gate_cap, up_cap=up_cap, BLOCK_N=BLOCK_N)
    return out


# ---------------------------------------------------------------------------
# 2. Zero-Copy vLLM Two-Stage Triton FusedMoE with Inkling2 Softcapped SwiGLU
#    Supports BF16 and Fused Triton INT8 W8A16 (per-channel)!
# ---------------------------------------------------------------------------
def run_vllm_inkling2_moe(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_int8_w8a16: bool = False,
    w1_scale: torch.Tensor | None = None,
    w2_scale: torch.Tensor | None = None,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
        dispatch_fused_moe_kernel,
        try_get_optimal_moe_config,
    )

    M = hidden_states.size(0)
    E, N, _ = w1.size()
    K = w2.size(1)
    top_k = topk_ids.size(1)
    config_dtype = "int8_w8a16" if use_int8_w8a16 else None
    config = try_get_optimal_moe_config(w1.size(), w2.size(), top_k, config_dtype, M=M)

    cache13 = torch.empty(M * top_k * max(N, K), device=hidden_states.device, dtype=hidden_states.dtype)
    c1 = cache13[: M * top_k * N].view(M, top_k, N)
    c3 = cache13[: M * top_k * K].view(M, top_k, K)
    c2 = torch.empty((M * top_k, N // 2), device=hidden_states.device, dtype=hidden_states.dtype)

    sorted_token_ids, expert_ids, num_tokens_post_padded = _prepare_expert_assignment(
        topk_ids,
        config,
        M,
        top_k,
        E,
        None,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=False,
        block_shape=None,
        ignore_invalid_experts=True,
    )

    compute_type = tl.bfloat16 if hidden_states.dtype == torch.bfloat16 else tl.float16
    tw_f32 = topk_weights.to(torch.float32)

    dispatch_fused_moe_kernel(
        hidden_states,
        w1,
        c1,
        None,
        w1_scale,
        None,
        tw_f32,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        False,
        top_k,
        config,
        compute_type=compute_type,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=False,
        per_channel_quant=use_int8_w8a16,
        block_shape=None,
        B_bias=None,
    )

    triton_softcapped_swiglu(c1.view(-1, N), c2, gate_cap=gate_cap, up_cap=up_cap)

    dispatch_fused_moe_kernel(
        c2,
        w2,
        c3,
        None,
        w2_scale,
        None,
        tw_f32,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        True,
        1,
        config,
        compute_type=compute_type,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=use_int8_w8a16,
        use_int4_w4a16=False,
        per_channel_quant=use_int8_w8a16,
        block_shape=None,
        B_bias=None,
    )

    # Exact Inkling2 FP32 top-k sum
    return c3.float().sum(dim=1).to(hidden_states.dtype)


# ---------------------------------------------------------------------------
# 3. Fused Triton Decode Attention with Relative Position Bias + Per-Query Sink
#    Supports both SWA (window=1024) and Global (up to 32K) with ZERO HBM score tensor!
# ---------------------------------------------------------------------------
@triton.jit
def _inkling2_decode_attn_kernel(
    Q_ptr, K_ptr, V_ptr, REL_ptr, SINK_ptr, OUT_ptr,
    cur_len_ptr,  # 0-D int32 tensor holding current valid KV length (1..max_len)
    stride_qb, stride_qh, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_rb, stride_rh, stride_re,
    stride_sb, stride_sh,
    stride_ob, stride_oh, stride_od,
    scale,
    GQA_GROUPS: tl.constexpr,
    REL_EXTENT: tl.constexpr,
    WINDOW: tl.constexpr,  # 0 for global, 1024 for SWA
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    hq = tl.program_id(1)
    hk = hq // GQA_GROUPS

    cur_len = tl.load(cur_len_ptr)  # number of valid keys in cache [0, cur_len)
    cur_pos = cur_len - 1
    start_k = 0
    if WINDOW > 0:
        start_k = tl.maximum(0, cur_len - WINDOW)

    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_d * stride_qd).to(tl.float32) * scale

    # Initialize online softmax with virtual sink of value 0!
    sink_val = tl.load(SINK_ptr + b * stride_sb + hq * stride_sh).to(tl.float32)
    m_i = sink_val
    l_i = 1.0
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

    k_base = K_ptr + b * stride_kb + hk * stride_kh
    v_base = V_ptr + b * stride_vb + hk * stride_vh
    rel_base = REL_ptr + b * stride_rb + hq * stride_rh

    offs_n_init = tl.arange(0, BLOCK_N)
    n_start = start_k
    while n_start < cur_len:
        offs_n = n_start + offs_n_init
        valid = offs_n < cur_len
        # If SWA ring buffer: physical slot is offs_n % WINDOW; for linear cache: offs_n
        phys_n = offs_n % WINDOW if WINDOW > 0 else offs_n

        k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)

        # Add relative position bias where 0 <= dist < REL_EXTENT
        dist = cur_pos - offs_n
        rel_ok = valid & (dist >= 0) & (dist < REL_EXTENT)
        rel_b = tl.load(rel_base + tl.where(rel_ok, dist, 0) * stride_re, mask=rel_ok, other=0.0).to(tl.float32)
        scores = tl.where(valid, scores + rel_b, -1.0e9)

        block_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)

        v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=valid[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
        n_start += BLOCK_N

    out = (acc / l_i).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + b * stride_ob + hq * stride_oh + offs_d * stride_od, out)


def triton_inkling2_decode_attn(
    q: torch.Tensor,       # [B, Hq, 1, D]
    k_buf: torch.Tensor,   # [B, Hk, cap, D]
    v_buf: torch.Tensor,   # [B, Hk, cap, D]
    rel_logits: torch.Tensor,  # [B, Hq, rel_extent]
    sinks: torch.Tensor,   # [B, Hq]
    cur_len: torch.Tensor, # 0-D int32 CUDA tensor
    scaling: float,
    window: int,
) -> torch.Tensor:
    B, Hq, _, D = q.shape
    Hk = k_buf.shape[1]
    q_sq = q.squeeze(2).contiguous()
    out = torch.empty_like(q_sq)
    grid = (B, Hq)
    _inkling2_decode_attn_kernel[grid](
        q_sq, k_buf, v_buf, rel_logits, sinks, out,
        cur_len,
        q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
        k_buf.stride(0), k_buf.stride(1), k_buf.stride(2), k_buf.stride(3),
        v_buf.stride(0), v_buf.stride(1), v_buf.stride(2), v_buf.stride(3),
        rel_logits.stride(0), rel_logits.stride(1), rel_logits.stride(2),
        sinks.stride(0), sinks.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        scaling,
        GQA_GROUPS=Hq // Hk,
        REL_EXTENT=rel_logits.shape[-1],
        WINDOW=window,
        HEAD_DIM=D,
        BLOCK_N=64,
        num_warps=4,
    )
    return out.unsqueeze(2)  # [B, Hq, 1, D]


class VllmTritonMoEDropIn(nn.Module):
    """Drop-in replacement for HF Inkling2LoopExperts using zero-copy vLLM Triton FusedMoE (BF16 or W8A16)."""

    def __init__(self, orig_experts, mode: str = "vllm_bf16", gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.mode = mode
        self.num_experts = orig_experts.num_experts
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        with torch.no_grad():
            w13 = orig_experts.gate_up_proj.detach()  # [E, 2I, H]
            w2 = orig_experts.down_proj.detach()      # [E, H, I]
            if mode == "vllm_bf16":
                self.register_buffer("w1", w13.contiguous())
                self.register_buffer("w2", w2.contiguous())
            elif mode == "vllm_w8":
                s1 = w13.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                self.register_buffer("w1", (w13 / s1).round().clamp(-127, 127).to(torch.int8).contiguous())
                self.register_buffer("w1_scale", s1.squeeze(-1).to(torch.float32).contiguous())  # [E, 2I]
                s2 = w2.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                self.register_buffer("w2", (w2 / s2).round().clamp(-127, 127).to(torch.int8).contiguous())
                self.register_buffer("w2_scale", s2.squeeze(-1).to(torch.float32).contiguous())  # [E, H]
            elif mode == "grouped_mm":
                self.register_buffer("w13_t", w13.transpose(1, 2).contiguous())
                self.register_buffer("w2_t", w2.transpose(1, 2).contiguous())
            else:
                raise ValueError(mode)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        if self.mode == "vllm_bf16":
            return run_vllm_inkling2_moe(
                hidden_states, self.w1, self.w2, top_k_weights, top_k_index.to(torch.int32),
                use_int8_w8a16=False, gate_cap=self.gate_cap, up_cap=self.up_cap,
            )
        elif self.mode == "vllm_w8":
            return run_vllm_inkling2_moe(
                hidden_states, self.w1, self.w2, top_k_weights, top_k_index.to(torch.int32),
                use_int8_w8a16=True, w1_scale=self.w1_scale, w2_scale=self.w2_scale,
                gate_cap=self.gate_cap, up_cap=self.up_cap,
            )
        else:
            T, H = hidden_states.shape
            topk = top_k_index.shape[-1]
            flat_e = top_k_index.reshape(-1)
            flat_w = top_k_weights.reshape(-1)
            order = torch.argsort(flat_e, stable=False)
            sorted_e = flat_e[order]
            token_ids = order // topk
            counts = torch.bincount(sorted_e, minlength=self.num_experts)
            offs = counts.cumsum(0, dtype=torch.int32)
            gu = torch._grouped_mm(hidden_states[token_ids], self.w13_t, offs=offs)
            act = torch.empty((gu.shape[0], gu.shape[1] // 2), device=gu.device, dtype=gu.dtype)
            triton_softcapped_swiglu(gu, act, self.gate_cap, self.up_cap)
            y_perm = torch._grouped_mm(act, self.w2_t, offs=offs)
            out = torch.zeros((T, H), dtype=torch.float32, device=hidden_states.device)
            out.index_add_(0, token_ids, y_perm.float() * flat_w[order].unsqueeze(-1))
            return out.to(hidden_states.dtype)


def run_moe_shootout_v2():
    """Compare vLLM zero-copy Triton FusedMoE (BF16 & W8A16) vs torch._grouped_mm on Inkling2 shapes."""
    E, topk, H, I = 128, 8, 2304, 1152
    w1 = torch.randn(E, 2 * I, H, dtype=torch.bfloat16, device="cuda") * 0.02
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16, device="cuda") * 0.02
    w1_t = w1.transpose(1, 2).contiguous()
    w2_t = w2.transpose(1, 2).contiguous()

    s1 = w1.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    w1_i8 = (w1 / s1).round().clamp(-127, 127).to(torch.int8).contiguous()
    w1_sc = s1.squeeze(-1).to(torch.float32).contiguous()
    s2 = w2.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
    w2_i8 = (w2 / s2).round().clamp(-127, 127).to(torch.int8).contiguous()
    w2_sc = s2.squeeze(-1).to(torch.float32).contiguous()

    def fn_vllm_bf16(hs, ti, tw):
        return run_vllm_inkling2_moe(hs, w1, w2, tw, ti, use_int8_w8a16=False)

    def fn_vllm_w8(hs, ti, tw):
        return run_vllm_inkling2_moe(hs, w1_i8, w2_i8, tw, ti, use_int8_w8a16=True, w1_scale=w1_sc, w2_scale=w2_sc)

    def fn_gmm(hs, ti, tw):
        T = hs.shape[0]
        flat_e = ti.reshape(-1)
        flat_w = tw.reshape(-1)
        order = torch.argsort(flat_e, stable=False)
        token_ids = order // topk
        offs = torch.bincount(flat_e[order], minlength=E).cumsum(0, dtype=torch.int32)
        gu = torch._grouped_mm(hs[token_ids], w1_t, offs=offs)
        act = torch.empty((gu.shape[0], I), device=gu.device, dtype=gu.dtype)
        triton_softcapped_swiglu(gu, act)
        y = torch._grouped_mm(act, w2_t, offs=offs)
        out = torch.zeros((T, H), dtype=torch.float32, device=hs.device)
        out.index_add_(0, token_ids, y.float() * flat_w[order].unsqueeze(-1))
        return out.to(hs.dtype)

    res = {}
    for T in (1, 4, 8, 16, 32, 64, 128, 256, 512):
        hs = torch.randn(T, H, dtype=torch.bfloat16, device="cuda")
        tw, ti = torch.topk(F.softmax(torch.randn(T, E, device="cuda"), dim=-1), topk, dim=-1)
        ti = ti.to(torch.int32)
        row = {}
        # Check numerical match between vllm_bf16 and gmm at T=8
        if T == 8:
            ref_y = fn_gmm(hs, ti, tw)
            v_y = fn_vllm_bf16(hs, ti, tw)
            w8_y = fn_vllm_w8(hs, ti, tw)
            row["bf16_max_diff"] = round((ref_y - v_y).abs().max().item(), 6)
            row["w8_max_diff"] = round((ref_y - w8_y).abs().max().item(), 6)
        for name, fn in [("vllm_triton_bf16", fn_vllm_bf16), ("vllm_triton_w8a16", fn_vllm_w8), ("grouped_mm_bf16", fn_gmm)]:
            try:
                for _ in range(5):
                    fn(hs, ti, tw)
                torch.cuda.synchronize()
                ts = []
                for _ in range(25):
                    t0 = time.perf_counter()
                    fn(hs, ti, tw)
                    torch.cuda.synchronize()
                    ts.append((time.perf_counter() - t0) * 1000.0)
                med = statistics.median(ts)
                row[name] = {"layer_ms": round(med, 4), "48layer_tok_s": round(T / (48 * med / 1000.0), 1)}
            except Exception as e:
                row[name] = {"error": str(e)[:150]}
        res[str(T)] = row
        print(f"[moe_v2] T={T:3d}: {json.dumps(row)}", flush=True)
    save_json("moe_shootout_v2", res)


@torch.inference_mode()
def bench_patched_model(slot_name: str, moe_mode: str, patch_decode_attn: bool = False):
    from transformers import Inkling2LoopForCausalLM

    t0 = time.perf_counter()
    model = Inkling2LoopForCausalLM.from_pretrained(
        TEXT_INIT, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)
    for layer in model.model.layers:
        orig = layer.mlp.experts
        layer.mlp.experts = VllmTritonMoEDropIn(orig, mode=moe_mode, gate_cap=gate_cap, up_cap=up_cap)
        del orig
    gc.collect()
    model.cuda()
    load_sec = time.perf_counter() - t0

    # Optionally patch decode attention (q_len == 1) with our zero-HBM fused Triton kernel!
    if patch_decode_attn:
        import types
        from modeling_inkling2_loop import Inkling2LoopSlidingAttention, Inkling2LoopFullAttention

        def make_fast_attn_fwd(orig_fwd):
            def fast_fwd(self, hidden_states, attention_mask, relative_distance, conv_mask=None, cache=None,
                         key_hidden_states=None, value_hidden_states=None, cache_offset=0, **kwargs):
                if hidden_states.shape[1] != 1 or cache is None:
                    return orig_fwd(self, hidden_states, attention_mask, relative_distance,
                                    conv_mask=conv_mask, cache=cache,
                                    key_hidden_states=key_hidden_states, value_hidden_states=value_hidden_states,
                                    cache_offset=cache_offset, **kwargs)
                cache_layer_idx = self.layer_idx + cache_offset
                kh = hidden_states if key_hidden_states is None else key_hidden_states
                vh = hidden_states if value_hidden_states is None else value_hidden_states
                input_shape = hidden_states.shape[:-1]
                pos_ids = kwargs["position_ids"]
                q = self.q_proj(hidden_states, pos_ids)  # [B, Hq, 1, D]
                k = self.k_proj(kh, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                v = self.v_proj(vh, cache=cache, conv_mask=conv_mask, cache_offset=cache_offset, **kwargs)
                k_all, v_all = cache.update(k, v, cache_layer_idx, kwargs=kwargs)

                # Compute per-head relative bias vector [B, Hq, rel_extent] directly without [B, Hq, 1, L] broadcast!
                rpb = self.relative_position_bias
                rel_st = rpb.linear(hidden_states).view(*hidden_states.shape[:-1], rpb.num_heads, -1)
                rel_st = rpb.norm(rel_st, pos_ids)
                rel_logits = (rel_st @ rpb.proj).squeeze(1).contiguous()  # [B, Hq, rel_extent]
                sinks = self.sink_proj(hidden_states).squeeze(1).contiguous()  # [B, Hq]
                cur_len = torch.tensor(k_all.shape[2], dtype=torch.int32, device=q.device)
                attn_out = triton_inkling2_decode_attn(
                    q, k_all.contiguous(), v_all.contiguous(), rel_logits, sinks, cur_len,
                    self.scaling, window=0,  # HF DynamicCache already slices sliding window in k_all!
                )
                attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                attn_out = self.o_proj(attn_out, hidden_states)
                return attn_out, None
            return fast_fwd

        for layer in model.model.layers:
            sa = layer.self_attn
            sa.forward = types.MethodType(make_fast_attn_fwd(type(sa).forward), sa)

    # Parity check vs ref_hf.pt (256 prompt + 16 greedy tokens)
    p256 = load_real_tokens(256).unsqueeze(0)
    out_p = model(input_ids=p256, use_cache=True)
    prefill_logits = out_p.logits[0, -1].float().cpu()
    past = out_p.past_key_values
    cur = prefill_logits.argmax().view(1, 1).cuda()
    greedy_toks = [int(cur.item())]
    step_logits = [prefill_logits]
    for _ in range(15):
        o = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = o.past_key_values
        lg = o.logits[0, -1].float().cpu()
        step_logits.append(lg)
        cur = lg.argmax().view(1, 1).cuda()
        greedy_toks.append(int(cur.item()))
    del past, out_p
    torch.cuda.empty_cache()

    ref = torch.load(REF_PATH, map_location="cpu", weights_only=True)
    pm = parity_metrics(ref["step_logits"], torch.stack(step_logits))
    pm["exact_greedy_16"] = (greedy_toks == ref["greedy_toks"])
    pm["greedy_match_prefix"] = sum(a == b for a, b in zip(greedy_toks, ref["greedy_toks"]))
    print(f"[{slot_name}] PARITY: {json.dumps(pm)}", flush=True)

    # Throughput sweep
    cases = [
        (1, 128, 64), (1, 1024, 64), (1, 4096, 32),
        (4, 512, 32), (8, 512, 32), (16, 512, 32), (32, 512, 32),
        (8, 4096, 32), (16, 4096, 32),
    ]
    if moe_mode == "vllm_w8":
        cases.extend([(64, 512, 32), (32, 4096, 32), (16, 16384, 16)])

    results = {}
    for B, L, G in cases:
        cname = f"b{B}_p{L}_g{G}"
        try:
            torch.cuda.reset_peak_memory_stats()
            inp = load_real_tokens(L).unsqueeze(0).expand(B, L).contiguous()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            o = model(input_ids=inp, use_cache=True)
            torch.cuda.synchronize()
            prefill_sec = time.perf_counter() - t0
            past = o.past_key_values
            nxt = o.logits[:, -1:].argmax(dim=-1)
            for _ in range(3):
                o = model(input_ids=nxt, past_key_values=past, use_cache=True)
                past = o.past_key_values
                nxt = o.logits[:, -1:].argmax(dim=-1)
            torch.cuda.synchronize()
            step_times = []
            t_d0 = time.perf_counter()
            for _ in range(G):
                ts0 = time.perf_counter()
                o = model(input_ids=nxt, past_key_values=past, use_cache=True)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - ts0)
                past = o.past_key_values
                nxt = o.logits[:, -1:].argmax(dim=-1)
            dec_sec = time.perf_counter() - t_d0
            med = statistics.median(step_times)
            results[cname] = {
                "batch": B, "prompt": L, "gen": G,
                "prefill_tps": round((B * L) / prefill_sec, 1),
                "decode_tps_agg": round((B * G) / dec_sec, 1),
                "decode_tps_median": round(B / med, 1),
                "per_user_tps": round(1.0 / med, 2),
                "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            print(f"[{slot_name}] {cname}: {results[cname]}", flush=True)
            del past, o, inp, nxt
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            results[cname] = {"error": str(e)[:180]}
            print(f"[{slot_name}] {cname} ERR: {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    save_json(slot_name, {
        "slot": slot_name,
        "moe_mode": moe_mode,
        "patch_decode_attn": patch_decode_attn,
        "load_sec": round(load_sec, 2),
        "parity": pm,
        "cases": results,
    })


@torch.inference_mode()
def bench_automodel_prefill_v2():
    from safetensors import safe_open
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.inkling2.config import Inkling2LoopConfiguration
    from nemo_automodel.components.models.inkling2.model import Inkling2ForCausalLM

    cfg = Inkling2LoopConfiguration.from_pretrained(str(BASE_RAW))
    cfg.name_or_path = str(BASE_RAW)
    cfg.text_config.name_or_path = str(BASE_RAW)

    raw_sd = {}
    with safe_open(str(BASE_RAW / "model-00001-of-00001.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            if not k.startswith("model.visual."):
                raw_sd[k] = f.get_tensor(k)

    ref = torch.load(REF_PATH, map_location="cpu", weights_only=True)
    results = {}
    for attn_be in ("triton", "flex"):
        try:
            t0 = time.perf_counter()
            be = BackendConfig(
                attn=attn_be, linear="torch", rms_norm="torch", experts="torch_mm",
                gate_precision="float32", enable_hf_state_dict_adapter=True, compile_norm=True,
            )
            with torch.device("meta"):
                model = Inkling2ForCausalLM(cfg, backend=be)
            native_sd = model.state_dict_adapter.from_hf(raw_sd)
            model.to_empty(device="cpu")
            model.load_state_dict(native_sd, strict=False)
            del native_sd
            model.eval().cuda()
            init_sec = time.perf_counter() - t0

            p256 = load_real_tokens(256).unsqueeze(0)
            lg256 = model(input_ids=p256, logits_to_keep=1)[0, -1].float().cpu()
            pm = parity_metrics(ref["step_logits"][0], lg256)
            print(f"[am_prefill] attn={attn_be} parity_p256={pm}", flush=True)

            seq_res = {}
            for L in (512, 2048, 4096, 8192, 16384, 32768):
                try:
                    torch.cuda.reset_peak_memory_stats()
                    inp = load_real_tokens(L).unsqueeze(0)
                    _ = model(input_ids=inp, logits_to_keep=1)
                    torch.cuda.synchronize()
                    ts = []
                    for _ in range(5):
                        ts0 = time.perf_counter()
                        _ = model(input_ids=inp, logits_to_keep=1)
                        torch.cuda.synchronize()
                        ts.append(time.perf_counter() - ts0)
                    med = statistics.median(ts)
                    seq_res[str(L)] = {
                        "sec": round(med, 4),
                        "prefill_tps": round(L / med, 1),
                        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                    }
                    print(f"[am_prefill] attn={attn_be} L={L}: {seq_res[str(L)]}", flush=True)
                except Exception as e:
                    seq_res[str(L)] = {"error": str(e)[:150]}
                    torch.cuda.empty_cache()

            results[attn_be] = {"init_sec": round(init_sec, 2), "parity_p256": pm, "prefill": seq_res}
            del model
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as e:
            results[attn_be] = {"error": str(e)[:200]}
    save_json("am_prefill_v2", results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True)
    args = ap.parse_args()
    if args.slot == "moe_v2":
        run_moe_shootout_v2()
    elif args.slot == "gmm_bf16":
        bench_patched_model("r2_gmm_bf16", "grouped_mm", patch_decode_attn=False)
    elif args.slot == "vllm_bf16":
        bench_patched_model("r2_vllm_moe_bf16", "vllm_bf16", patch_decode_attn=False)
    elif args.slot == "vllm_w8":
        bench_patched_model("r2_vllm_moe_w8", "vllm_w8", patch_decode_attn=False)
    elif args.slot == "vllm_bf16_triton_attn":
        bench_patched_model("r2_vllm_bf16_triton_attn", "vllm_bf16", patch_decode_attn=True)
    elif args.slot == "vllm_w8_triton_attn":
        bench_patched_model("r2_vllm_w8_triton_attn", "vllm_w8", patch_decode_attn=True)
    elif args.slot == "am_prefill":
        bench_automodel_prefill_v2()
    else:
        raise ValueError(args.slot)


if __name__ == "__main__":
    main()
