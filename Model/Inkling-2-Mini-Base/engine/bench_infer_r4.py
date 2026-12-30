"""Chunked prefill and static KV cache inference utilities for Inkling-2-Mini-Base.

Upgrades over R3:
  1. A100 SM80 vLLM FusedMoE Triton Config Auto-Tuner for E=128, N=1152, H=2304 (both W8A16 & BF16),
     eliminating vLLM's sub-optimal fallback config across M=1, 8, 32, 64, 128.
  2. Sub-batch Chunked Prefill (<= 16,384 tokens/chunk) + MoE token chunking (<= 16,384 tokens),
     eliminating the int32 index overflow at B*L*8*2304 > 2^31 (b32_p4096) and slashing peak prefill VRAM.
  3. High-concurrency push to b96 & b128 on single A100-80GB (W8A16) + 16K & 32K long-context decode.
  4. Full acceptance gate:
     - 16/16 exact greedy & KL parity through the captured CUDA Graph vs ref_hf.pt
     - Real-text fluent generation & 16K Needle-in-a-Haystack retrieval test via captured CUDA Graph
     - GPU Utilization % & Power (W) telemetry.
"""
import argparse
import gc
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ink2_paths as _ink2p

_ink2p.setup_sys_path()

from bench_infer_r2 import (
    triton_softcapped_swiglu,
    load_real_tokens,
    TEXT_INIT,
    REF_PATH as REF_PT,
)


def compute_kl_metrics(ref_logits: torch.Tensor, cand_logits: torch.Tensor) -> dict:
    r = ref_logits.float()
    c = cand_logits.float()
    v = min(r.shape[-1], c.shape[-1])
    r, c = r[..., :v], c[..., :v]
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
from bench_infer_r3 import (
    _kv_write_kernel,
    _inkling2_static_decode_attn_kernel,
)

OUT = _ink2p.LOOP_ROOT / "Outputs/inkling2/infer_r4"
BASE_RAW = _ink2p.BASE_RAW


class SingleGpuTelemetry:
    def __init__(self, interval=0.25):
        self.interval = interval
        self.stop_ev = threading.Event()
        self.samples = []
        self.th = None
        # Query only the visible CUDA device (CUDA_VISIBLE_DEVICES maps it to index 0, or query all and pick bus_id)
        props = torch.cuda.get_device_properties(0)
        self.pci_bus = f"{props.pci_domain_id:08X}:{props.pci_bus_id:02X}:{props.pci_device_id:02X}.0"

    def _run(self):
        while not self.stop_ev.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", f"--id={self.pci_bus}",
                     "--query-gpu=utilization.gpu,power.draw,memory.used",
                     "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                u, p, m = [float(x.strip()) for x in out.split(",")]
                self.samples.append((u, p, m / 1024.0))
            except Exception:
                pass
            self.stop_ev.wait(self.interval)

    def start(self):
        self.samples = []
        self.stop_ev.clear()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def stop(self):
        self.stop_ev.set()
        if self.th:
            self.th.join(timeout=2)
        if not self.samples:
            return {}
        return {
            "gpu_util_pct_med": round(statistics.median(s[0] for s in self.samples), 1),
            "power_w_med": round(statistics.median(s[1] for s in self.samples), 1),
        }


# ---------------------------------------------------------------------------
# 1. Tuned + Chunked vLLM Two-Stage Triton FusedMoE (with custom override_config)
# ---------------------------------------------------------------------------
def run_vllm_inkling2_moe_tuned(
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
    config_override: dict | None = None,
) -> torch.Tensor:
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
        dispatch_fused_moe_kernel,
        try_get_optimal_moe_config,
    )

    M = hidden_states.size(0)
    # Chunk large prefill batches to avoid int32 overflow in Triton MoE (M * 8 * 2304 < 2^31)
    if M > 16384:
        chunks = []
        for s in range(0, M, 16384):
            e = min(M, s + 16384)
            chunks.append(
                run_vllm_inkling2_moe_tuned(
                    hidden_states[s:e], w1, w2, topk_weights[s:e], topk_ids[s:e],
                    use_int8_w8a16=use_int8_w8a16, w1_scale=w1_scale, w2_scale=w2_scale,
                    gate_cap=gate_cap, up_cap=up_cap, config_override=config_override,
                )
            )
        return torch.cat(chunks, dim=0)

    E, N, _ = w1.size()
    K = w2.size(1)
    top_k = topk_ids.size(1)
    if config_override is not None:
        config = config_override
    else:
        config_dtype = "int8_w8a16" if use_int8_w8a16 else None
        config = try_get_optimal_moe_config(w1.size(), w2.size(), top_k, config_dtype, M=M)

    cache13 = torch.empty(M * top_k * max(N, K), device=hidden_states.device, dtype=hidden_states.dtype)
    c1 = cache13[: M * top_k * N].view(M, top_k, N)
    c3 = cache13[: M * top_k * K].view(M, top_k, K)
    c2 = torch.empty((M * top_k, N // 2), device=hidden_states.device, dtype=hidden_states.dtype)

    sorted_token_ids, expert_ids, num_tokens_post_padded = _prepare_expert_assignment(
        topk_ids, config, M, top_k, E, None,
        use_int8_w8a16=use_int8_w8a16, use_int4_w4a16=False,
        block_shape=None, ignore_invalid_experts=True,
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
    return c3.sum(dim=1, dtype=torch.float32).to(hidden_states.dtype)


def autotune_a100_moe_configs(use_int8_w8a16: bool) -> dict[int, dict]:
    """Load cached A100 SM80 MoE configs or microbenchmark if not yet cached."""
    tag = "w8" if use_int8_w8a16 else "bf16"
    cache_path = OUT / f"moe_a100_tuned_{tag}.json"
    if cache_path.exists():
        rep = json.loads(cache_path.read_text())
        best_by_m = {int(k): v["best_cfg"] for k, v in rep.items()}
        print(f"[moe_tune {tag}] Loaded cached A100 configs from {cache_path}", flush=True)
        return best_by_m
    E, H, I, topk = 128, 2304, 1152, 8
    device = torch.device("cuda")
    w1_bf = torch.randn(E, 2 * I, H, device=device, dtype=torch.bfloat16) * 0.02
    w2_bf = torch.randn(E, H, I, device=device, dtype=torch.bfloat16) * 0.02
    if use_int8_w8a16:
        s1 = w1_bf.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        w1 = torch.clamp(torch.round(w1_bf.float() / s1), -127, 127).to(torch.int8).contiguous()
        w1_scale = s1.squeeze(-1).to(torch.bfloat16).contiguous()
        s2 = w2_bf.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        w2 = torch.clamp(torch.round(w2_bf.float() / s2), -127, 127).to(torch.int8).contiguous()
        w2_scale = s2.squeeze(-1).to(torch.bfloat16).contiguous()
    else:
        w1, w2, w1_scale, w2_scale = w1_bf, w2_bf, None, None

    candidates = [
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 2},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3},
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 4},
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3},
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 4},
    ]

    buckets = [1, 8, 32, 64, 128]
    best_by_m = {}
    report = {}
    for M in buckets:
        x = torch.randn(M, H, device=device, dtype=torch.bfloat16)
        topk_ids = torch.randint(0, E, (M, topk), device=device, dtype=torch.int32)
        topk_w = torch.softmax(torch.randn(M, topk, device=device, dtype=torch.float32), dim=-1)

        # Measure default vLLM fallback first
        def time_cfg(cfg):
            for _ in range(3):
                run_vllm_inkling2_moe_tuned(
                    x, w1, w2, topk_w, topk_ids,
                    use_int8_w8a16=use_int8_w8a16, w1_scale=w1_scale, w2_scale=w2_scale,
                    config_override=cfg,
                )
            torch.cuda.synchronize()
            ts = []
            for _ in range(12):
                t0 = time.perf_counter()
                run_vllm_inkling2_moe_tuned(
                    x, w1, w2, topk_w, topk_ids,
                    use_int8_w8a16=use_int8_w8a16, w1_scale=w1_scale, w2_scale=w2_scale,
                    config_override=cfg,
                )
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1000.0)
            return statistics.median(ts)

        def_ms = time_cfg(None)
        best_ms = def_ms
        best_cfg = None
        for cfg in candidates:
            try:
                ms = time_cfg(cfg)
                if ms < best_ms:
                    best_ms = ms
                    best_cfg = cfg
            except Exception:
                pass
        best_by_m[M] = best_cfg
        report[str(M)] = {
            "default_ms": round(def_ms, 4),
            "tuned_ms": round(best_ms, 4),
            "speedup": round(def_ms / best_ms, 3),
            "best_cfg": best_cfg,
        }
        print(f"[moe_tune {'w8' if use_int8_w8a16 else 'bf16'}] M={M:3d}: default={def_ms:.3f}ms -> tuned={best_ms:.3f}ms ({def_ms/best_ms:.2f}x) cfg={best_cfg}", flush=True)

    del w1, w2, w1_bf, w2_bf, w1_scale, w2_scale
    gc.collect()
    torch.cuda.empty_cache()
    tag = "w8" if use_int8_w8a16 else "bf16"
    (OUT / f"moe_a100_tuned_{tag}.json").write_text(json.dumps(report, indent=2) + "\n")
    return best_by_m


class TunedVllmTritonMoE(nn.Module):
    def __init__(self, orig_experts, use_int8_w8a16: bool, tuned_cfgs: dict[int, dict], gate_cap: float = 4.0, up_cap: float = 25.0):
        super().__init__()
        self.use_int8_w8a16 = use_int8_w8a16
        self.tuned_cfgs = tuned_cfgs
        self.gate_cap = gate_cap
        self.up_cap = up_cap
        with torch.no_grad():
            w1_raw = orig_experts.gate_up_proj.detach()
            w2_raw = orig_experts.down_proj.detach()
            if use_int8_w8a16:
                s1 = w1_raw.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                w1_q = torch.clamp(torch.round(w1_raw.float() / s1), -127, 127).to(torch.int8).contiguous()
                self.register_buffer("w1", w1_q)
                self.register_buffer("w1_scale", s1.squeeze(-1).to(torch.bfloat16).contiguous())
                s2 = w2_raw.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
                w2_q = torch.clamp(torch.round(w2_raw.float() / s2), -127, 127).to(torch.int8).contiguous()
                self.register_buffer("w2", w2_q)
                self.register_buffer("w2_scale", s2.squeeze(-1).to(torch.bfloat16).contiguous())
            else:
                self.register_buffer("w1", w1_raw.contiguous())
                self.register_buffer("w2", w2_raw.contiguous())
                self.w1_scale = None
                self.w2_scale = None

    def _pick_cfg(self, M: int):
        if M <= 2:
            return self.tuned_cfgs.get(1)
        elif M <= 16:
            return self.tuned_cfgs.get(8)
        elif M <= 48:
            return self.tuned_cfgs.get(32)
        elif M <= 96:
            return self.tuned_cfgs.get(64)
        else:
            return self.tuned_cfgs.get(128)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        M = hidden_states.size(0)
        cfg = self._pick_cfg(M)
        return run_vllm_inkling2_moe_tuned(
            hidden_states, self.w1, self.w2, top_k_weights, top_k_index.to(torch.int32),
            use_int8_w8a16=self.use_int8_w8a16, w1_scale=self.w1_scale, w2_scale=self.w2_scale,
            gate_cap=self.gate_cap, up_cap=self.up_cap, config_override=cfg,
        )


# ---------------------------------------------------------------------------
# 2. Static Cache with Sub-Batch Prefill Slicing (supports B*L >> 16K cleanly!)
# ---------------------------------------------------------------------------
class ChunkedInkling2StaticCache:
    def __init__(self, config, batch_size: int, max_global_len: int, device="cuda", dtype=torch.bfloat16):
        self.config = config
        self.batch_size = batch_size
        self.max_global_len = max_global_len
        self.device = torch.device(device)
        self.dtype = dtype
        self.window = int(config.sliding_window_size)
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
            cap = self.window if self.is_sliding[slot] else max_global_len
            self.k_bufs.append(torch.zeros((batch_size, self.n_kv, cap, self.head_dim), dtype=dtype, device=self.device))
            self.v_bufs.append(torch.zeros((batch_size, self.n_kv, cap, self.head_dim), dtype=dtype, device=self.device))

        self.pos_buf = torch.zeros((), dtype=torch.int32, device=self.device)
        self.b_slice: tuple[int, int] | None = None  # non-None only during chunked prefill!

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
        kb = self.k_bufs[slot]
        vb = self.v_bufs[slot]
        if self.b_slice is not None:
            b0, b1 = self.b_slice
            kb = kb[b0:b1]
            vb = vb[b0:b1]
        if self.is_sliding[slot]:
            W = self.window
            if L <= W:
                kb[:, :, :L, :].copy_(k)
                vb[:, :, :L, :].copy_(v)
            else:
                tail_k = k[:, :, -W:, :]
                tail_v = v[:, :, -W:, :]
                pos = torch.arange(L - W, L, device=k.device) % W
                kb[:, :, pos, :] = tail_k
                vb[:, :, pos, :] = tail_v
        else:
            kb[:, :, :L, :].copy_(k)
            vb[:, :, :L, :].copy_(v)

    def write_kv_decode(self, slot: int, k: torch.Tensor, v: torch.Tensor):
        ks = k.squeeze(2).contiguous()
        vs = v.squeeze(2).contiguous()
        kb, vb = self.k_bufs[slot], self.v_bufs[slot]
        W = self.window if self.is_sliding[slot] else 0
        _kv_write_kernel[(self.batch_size, self.n_kv)](
            ks, vs, kb, vb, self.pos_buf,
            ks.stride(0), ks.stride(1), ks.stride(2),
            kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
            WINDOW=W, HEAD_DIM=self.head_dim,
        )


def install_r4_patches(model, use_int8_w8a16: bool, tuned_cfgs: dict[int, dict]):
    from nemo_automodel.components.models.inkling2.triton_attention import relative_attention as am_triton_attn

    gate_cap = float(getattr(model.config, "mlp_gate_softcap", 4.0) or 4.0)
    up_cap = float(getattr(model.config, "mlp_up_softcap", 25.0) or 25.0)

    for layer in model.model.layers:
        orig = layer.mlp.experts
        layer.mlp.experts = TunedVllmTritonMoE(
            orig, use_int8_w8a16=use_int8_w8a16, tuned_cfgs=tuned_cfgs, gate_cap=gate_cap, up_cap=up_cap
        )
        del orig

    def make_static_sconv_fwd():
        def fwd(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            B, L, C = hidden_states.shape
            in_dtype = hidden_states.dtype
            x = hidden_states.float()
            residual = x
            w = self.conv1d.weight.float().squeeze(1)
            st = cache.get_conv_state(slot, self.conv_idx, C)
            if L == 1:
                xt = x.squeeze(1)
                out = (
                    st[:, :, 0] * w[:, 0]
                    + st[:, :, 1] * w[:, 1]
                    + st[:, :, 2] * w[:, 2]
                    + xt * w[:, 3]
                )
                st[:, :, 0].copy_(st[:, :, 1])
                st[:, :, 1].copy_(st[:, :, 2])
                st[:, :, 2].copy_(xt)
                out = (out.unsqueeze(1) + residual) * (1.0 / math.sqrt(self.conv_kernel_size + 1))
                return out.to(in_dtype)
            else:
                x_t = x.transpose(1, 2)
                out_t = F.conv1d(x_t, self.conv1d.weight.float(), padding=self.conv_kernel_size - 1, groups=C)[..., :L]
                if L >= self.conv_kernel_size - 1:
                    st.copy_(x_t[:, :, -(self.conv_kernel_size - 1) :])
                else:
                    st.zero_()
                    st[:, :, -L:].copy_(x_t)
                out = (out_t.transpose(1, 2) + residual) * (1.0 / math.sqrt(self.conv_kernel_size + 1))
                return out.to(in_dtype)
        return fwd

    def make_static_dyn_sconv_fwd():
        def fwd(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
            slot = self.layer_idx + cache_offset
            B, L, C = hidden_states.shape
            in_dtype = hidden_states.dtype
            K = self.conv_kernel_size
            dyn_w = self.weight_proj(dynamic_input).float().view(B, L, self.num_heads, 1, K)
            weights = self.static_weight.float().T.view(self.num_heads, -1, K) + dyn_w
            x = hidden_states.float()
            residual = x
            st = cache.get_conv_state(slot, self.conv_idx, C)
            if L == 1:
                xt = x.squeeze(1)
                w0 = weights[:, 0]
                s0 = xt.view(B, self.num_heads, -1)
                s1 = st[:, :, 2].view(B, self.num_heads, -1)
                s2 = st[:, :, 1].view(B, self.num_heads, -1)
                s3 = st[:, :, 0].view(B, self.num_heads, -1)
                out = (s0 * w0[..., 0] + s1 * w0[..., 1] + s2 * w0[..., 2] + s3 * w0[..., 3]).reshape(B, 1, C)
                st[:, :, 0].copy_(st[:, :, 1])
                st[:, :, 1].copy_(st[:, :, 2])
                st[:, :, 2].copy_(xt)
                out = (out + residual) * (1.0 / math.sqrt(2 * K + 1))
                return out.to(in_dtype)
            else:
                x_t = x.transpose(1, 2)
                if L >= K - 1:
                    st.copy_(x_t[:, :, -(K - 1) :])
                else:
                    st.zero_()
                    st[:, :, -L:].copy_(x_t)
                ctx = F.pad(x_t, (K - 1, 0))
                windows = ctx.unfold(-1, K, 1).flip(-1).transpose(1, 2).reshape(B, L, self.num_heads, -1, K)
                out = (windows * weights).sum(-1).reshape(B, L, C)
                out = (out + residual) * (1.0 / math.sqrt(2 * K + 1))
                return out.to(in_dtype)
        return fwd

    def make_static_attn_fwd():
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
                W = cache.window if cache.is_sliding[slot] else 0
                q_sq = q.squeeze(2).contiguous()
                rl_sq = rel_logits.squeeze(1).contiguous()
                sk_sq = sinks.squeeze(1).contiguous()
                out = torch.empty_like(q_sq)
                _inkling2_static_decode_attn_kernel[(B, self.num_heads)](
                    q_sq, kb, vb, rl_sq, sk_sq, out,
                    cache.pos_buf,
                    q_sq.stride(0), q_sq.stride(1), q_sq.stride(2),
                    kb.stride(0), kb.stride(1), kb.stride(2), kb.stride(3),
                    vb.stride(0), vb.stride(1), vb.stride(2), vb.stride(3),
                    rl_sq.stride(0), rl_sq.stride(1), rl_sq.stride(2),
                    sk_sq.stride(0), sk_sq.stride(1),
                    out.stride(0), out.stride(1), out.stride(2),
                    self.scaling,
                    GQA_GROUPS=self.num_key_value_groups,
                    REL_EXTENT=rpb.rel_extent,
                    WINDOW=W,
                    HEAD_DIM=self.head_dim,
                    BLOCK_N=64,
                    num_warps=4,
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
                    valid=valid,
                    positions=pos_b,
                    key_valid=valid,
                    key_positions=pos_b,
                    query_offset=0,
                    window=win,
                ).to(q.dtype)
                attn_out = ctx.reshape(B, L, -1)

            return self.o_proj(attn_out, hidden_states), None
        return fwd

    for m in model.modules():
        cls_name = type(m).__name__
        if cls_name == "Inkling2LoopShortConvolution":
            m.forward = types.MethodType(make_static_sconv_fwd(), m)
        elif cls_name == "Inkling2LoopDynamicShortConvolution":
            m.forward = types.MethodType(make_static_dyn_sconv_fwd(), m)
        elif cls_name in ("Inkling2LoopSlidingAttention", "Inkling2LoopFullAttention"):
            m.forward = types.MethodType(make_static_attn_fwd(), m)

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

    model.model.fast_forward = types.MethodType(fast_model_forward, model.model)


class R4UltraRunner:
    def __init__(self, model):
        self.model = model
        self.config = model.config

    @torch.inference_mode()
    def _step_logits(self, input_ids: torch.Tensor, position_ids: torch.Tensor, cache: ChunkedInkling2StaticCache) -> torch.Tensor:
        h = self.model.model.fast_forward(input_ids, position_ids, cache)
        h_last = h[:, -1:, :]
        logits = self.model.lm_head(h_last)
        if self.model.logit_softcap is not None:
            logits = self.model.logit_softcap(logits)
        return logits

    @torch.inference_mode()
    def _prefill_chunked(self, inp: torch.Tensor, cache: ChunkedInkling2StaticCache) -> torch.Tensor:
        """Prefill inp [B, L] in sub-batches so each sub-batch has <= 16,384 tokens."""
        B, L = inp.shape
        pos_pre = torch.arange(L, device="cuda", dtype=torch.long).unsqueeze(0)
        b_chunk = max(1, 16384 // L)
        if B <= b_chunk:
            cache.b_slice = None
            return self._step_logits(inp, pos_pre, cache)
        outs = []
        for b0 in range(0, B, b_chunk):
            b1 = min(B, b0 + b_chunk)
            cache.b_slice = (b0, b1)
            outs.append(self._step_logits(inp[b0:b1], pos_pre, cache))
        cache.b_slice = None
        return torch.cat(outs, dim=0)

    @torch.inference_mode()
    def run_parity_and_16k_needle(self) -> dict:
        from transformers import AutoTokenizer

        ref = torch.load(REF_PT, map_location="cpu", weights_only=False)
        p256 = load_real_tokens(256).unsqueeze(0).cuda()
        ref_dec_logits = ref["step_logits"]
        ref_gen = ref["greedy_toks"]

        cache = ChunkedInkling2StaticCache(self.config, batch_size=1, max_global_len=320)
        lg0 = self._prefill_chunked(p256, cache)[0, -1].float().cpu()
        tok0 = int(lg0.argmax().item())
        static_in = torch.tensor([[tok0]], dtype=torch.long, device="cuda")
        static_pos = torch.tensor([[256]], dtype=torch.long, device="cuda")
        cache.pos_buf.fill_(256)

        g = torch.cuda.CUDAGraph()
        cache.pos_buf.fill_(256)
        with torch.cuda.graph(g):
            static_out = self._step_logits(static_in, static_pos, cache)
            static_nxt = static_out[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()

        # Re-prefill cleanly, then run 16 steps THROUGH the captured CUDA Graph!
        cache = ChunkedInkling2StaticCache(self.config, batch_size=1, max_global_len=320)
        lg0 = self._prefill_chunked(p256, cache)[0, -1].float().cpu()
        tok0 = int(lg0.argmax().item())
        static_in.fill_(tok0)
        g = torch.cuda.CUDAGraph()
        # Capture on fresh dummy buffer first, no — recapture cleanly on a warmup clone then reset!
        cache_cap = ChunkedInkling2StaticCache(self.config, batch_size=1, max_global_len=320)
        _ = self._prefill_chunked(p256, cache_cap)
        for w in range(2):
            static_pos.fill_(256 + w)
            cache_cap.pos_buf.fill_(256 + w)
            _ = self._step_logits(static_in, static_pos, cache_cap)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        static_pos.fill_(256)
        cache_cap.pos_buf.fill_(256)
        with torch.cuda.graph(g):
            static_out = self._step_logits(static_in, static_pos, cache_cap)
            static_nxt = static_out[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()

        # Re-prefill cache_cap in-place so graph buffers hold exact prompt KV & conv states!
        lg0 = self._prefill_chunked(p256, cache_cap)[0, -1].float().cpu()
        tok0 = int(lg0.argmax().item())
        static_in.fill_(tok0)
        cand_logits = [lg0]
        cand_toks = [tok0]
        for s in range(1, 16):
            static_pos.fill_(255 + s)
            cache_cap.pos_buf.fill_(255 + s)
            g.replay()
            torch.cuda.synchronize()
            lg = static_out[0, -1].float().cpu().clone()
            tk = int(static_nxt.item())
            cand_logits.append(lg)
            cand_toks.append(tk)
            static_in.fill_(tk)

        pm = compute_kl_metrics(ref_dec_logits, torch.stack(cand_logits, dim=0))
        pm["exact_greedy_16"] = (cand_toks == ref_gen)
        pm["greedy_match_prefix"] = sum(1 for a, b in zip(cand_toks, ref_gen) if a == b)
        del g, cache, cache_cap
        gc.collect()
        torch.cuda.empty_cache()

        # Long-context 16K Needle-in-a-Haystack + fluency check via CUDA Graph!
        tok = AutoTokenizer.from_pretrained(str(BASE_RAW), local_files_only=True)
        needle = "\nImportant note: The secret vault passcode is 739184.\n"
        filler = "The quick brown fox jumps over the lazy dog while solving algebra equations on a chalkboard. "
        head_ids = tok.encode("Read the following document carefully and remember all facts.\n" + filler * 250, add_special_tokens=True)
        needle_ids = tok.encode(needle, add_special_tokens=False)
        tail_ids = tok.encode(filler * 650 + "\nQuestion: What is the secret vault passcode mentioned earlier?\nAnswer: The secret vault passcode is", add_special_tokens=False)
        full_ids = (head_ids + needle_ids + tail_ids)[:16384]
        # Ensure exact 16,384 tokens by placing tail at the very end
        pad_needed = 16384 - len(needle_ids) - len(tail_ids)
        if pad_needed > 0:
            filler_ids = tok.encode(filler, add_special_tokens=False)
            mid = (filler_ids * ((pad_needed // len(filler_ids)) + 2))[:pad_needed]
            full_ids = mid[: len(mid) // 2] + needle_ids + mid[len(mid) // 2 :] + tail_ids
        inp16 = torch.tensor([full_ids], dtype=torch.long, device="cuda")
        L16 = inp16.shape[1]

        cache16 = ChunkedInkling2StaticCache(self.config, batch_size=1, max_global_len=L16 + 64)
        lg16 = self._prefill_chunked(inp16, cache16)
        tok16 = int(lg16[0, -1].argmax().item())
        s_in = torch.tensor([[tok16]], dtype=torch.long, device="cuda")
        s_pos = torch.tensor([[L16]], dtype=torch.long, device="cuda")
        cache16.pos_buf.fill_(L16)
        # Warmup 1 step on separate copy? Capture graph directly on cache16 then re-prefill!
        for w in range(2):
            s_pos.fill_(L16 + w)
            cache16.pos_buf.fill_(L16 + w)
            _ = self._step_logits(s_in, s_pos, cache16)
        torch.cuda.synchronize()
        g16 = torch.cuda.CUDAGraph()
        s_pos.fill_(L16)
        cache16.pos_buf.fill_(L16)
        with torch.cuda.graph(g16):
            s_out = self._step_logits(s_in, s_pos, cache16)
            s_nxt = s_out[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()

        # Re-prefill exact 16K prompt and decode 32 tokens through CUDA Graph
        lg16 = self._prefill_chunked(inp16, cache16)
        tok16 = int(lg16[0, -1].argmax().item())
        s_in.fill_(tok16)
        gen_ids = [tok16]
        for step_i in range(31):
            s_pos.fill_(L16 + step_i)
            cache16.pos_buf.fill_(L16 + step_i)
            g16.replay()
            torch.cuda.synchronize()
            tk = int(s_nxt.item())
            gen_ids.append(tk)
            s_in.fill_(tk)
        gen_text = tok.decode(gen_ids, skip_special_tokens=True)
        pm["needle_16k_len"] = L16
        pm["needle_16k_pass"] = ("739184" in gen_text)
        pm["needle_16k_text"] = gen_text[:160]

        del g16, cache16, inp16
        gc.collect()
        torch.cuda.empty_cache()
        return pm

    @torch.inference_mode()
    def bench_case(self, B: int, L: int, G: int, record_tel: bool = False) -> dict:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_len = L + G + 16
        cache = ChunkedInkling2StaticCache(self.config, batch_size=B, max_global_len=max_len)
        inp = load_real_tokens(L).unsqueeze(0).expand(B, L).contiguous()

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg_pre = self._prefill_chunked(inp, cache)
        torch.cuda.synchronize()
        prefill_sec = time.perf_counter() - t0
        nxt = lg_pre[:, -1:].argmax(dim=-1)

        static_in = nxt.clone()
        static_pos = torch.full((1, 1), L, dtype=torch.long, device="cuda")
        cache.pos_buf.fill_(L)
        for w in range(3):
            static_pos.fill_(L + w)
            cache.pos_buf.fill_(L + w)
            lg = self._step_logits(static_in, static_pos, cache)
            static_in.copy_(lg[:, -1:].argmax(dim=-1))
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        static_pos.fill_(L + 3)
        cache.pos_buf.fill_(L + 3)
        with torch.cuda.graph(g):
            static_out = self._step_logits(static_in, static_pos, cache)
            static_nxt = static_out[:, -1:].argmax(dim=-1)
        torch.cuda.synchronize()

        tel = SingleGpuTelemetry(0.2) if record_tel else None
        if tel:
            tel.start()
        step_times = []
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        for step_i in range(G):
            p = L + 4 + step_i
            static_pos.fill_(p)
            cache.pos_buf.fill_(p)
            ts0 = time.perf_counter()
            g.replay()
            static_in.copy_(static_nxt)
            torch.cuda.synchronize()
            step_times.append(time.perf_counter() - ts0)
        dec_sec = time.perf_counter() - t_dec0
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
            "decode_sec": round(dec_sec, 4),
            "decode_tps_agg": round((B * G) / dec_sec, 1),
            "decode_tps_median": round(B / med, 1),
            "per_user_tps": round(1.0 / med, 2),
            "step_ms_median": round(med * 1000.0, 2),
            "peak_gib": round(peak_gib, 2),
            **tel_stats,
        }


def run_slot(slot_name: str, use_int8_w8a16: bool, cases: list[tuple[int, int, int, bool]]):
    from transformers import Inkling2LoopForCausalLM

    tuned_cfgs = autotune_a100_moe_configs(use_int8_w8a16=use_int8_w8a16)

    t0 = time.perf_counter()
    model = Inkling2LoopForCausalLM.from_pretrained(
        TEXT_INIT, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    )
    model.eval()
    install_r4_patches(model, use_int8_w8a16=use_int8_w8a16, tuned_cfgs=tuned_cfgs)
    model.cuda()
    load_sec = time.perf_counter() - t0
    runner = R4UltraRunner(model)

    pm = runner.run_parity_and_16k_needle()
    print(f"[{slot_name}] PARITY + 16K NEEDLE: {json.dumps(pm)}", flush=True)

    results = {}
    for B, L, G, rec_tel in cases:
        cname = f"b{B}_p{L}_g{G}_cg"
        try:
            r = runner.bench_case(B, L, G, record_tel=rec_tel)
            results[cname] = r
            print(f"[{slot_name}] {cname}: {json.dumps(r)}", flush=True)
        except Exception as e:
            results[cname] = {"error": str(e)[:200]}
            print(f"[{slot_name}] {cname} ERR: {e}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    (OUT / f"{slot_name}.json").write_text(json.dumps({
        "slot": slot_name,
        "use_int8_w8a16": use_int8_w8a16,
        "load_sec": round(load_sec, 2),
        "parity": pm,
        "cases": results,
    }, indent=2) + "\n")
    print(f"[{slot_name}] SAVED -> {OUT / f'{slot_name}.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slot", required=True, choices=["w8", "bf16"])
    args = ap.parse_args()
    if args.slot == "w8":
        run_slot("r4_ultra_w8_tuned", True, [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, False),
            (8, 512, 64, False),
            (16, 512, 64, False),
            (32, 512, 64, True),
            (64, 512, 64, True),
            (96, 512, 64, True),
            (128, 512, 64, True),
            (16, 4096, 32, False),
            (32, 4096, 32, True),
            (4, 16384, 32, False),
            (8, 16384, 32, True),
            (4, 32768, 32, False),
        ])
    else:
        run_slot("r4_ultra_bf16_tuned", False, [
            (1, 512, 64, True),
            (1, 4096, 64, False),
            (1, 16384, 64, False),
            (1, 32768, 64, False),
            (8, 512, 64, False),
            (16, 512, 64, False),
            (32, 512, 64, True),
            (48, 512, 64, True),
            (8, 4096, 32, False),
            (16, 4096, 32, True),
            (4, 16384, 32, False),
            (8, 16384, 32, True),
        ])


if __name__ == "__main__":
    main()
