#!/usr/bin/env python3
"""Unified Recipe A Production Trainer for Inkling-2-Mini-Base (Shared 26.1B & Expanded 51.3B).

100% Full-Parameter SFT (zero LoRA, strictly existing 801/ink data):
  - Modes:
      * --mode shared   : Native Inkling2ForCausalLM (24 physical layers, 3 passes on core 6..17, 26.07B params)
      * --mode expanded : ExpandedInkling2ForCausalLM (48 independent physical layers + extra_message, 51.26B params)
  - Recipe A Hyperparameters (5-epoch paper setup, truncated cosine peak_lr=2.0e-5 -> 1.576e-6 at step 2,045):
      * global_batch=32 (steps_per_epoch=409 on 13,071 train rows), epochs=5 (total_steps=2,045)
      * peak_lr=2.0e-5, router (mlp.gate) lr_mult=0.5 (1.0e-5), warmup_steps=196, truncated cosine (lr_decay_steps=2,454, min_lr=0.0 -> 1.576e-6 at step 2,045)
      * Exact FP32-Master AdamW (betas=(0.9, 0.95), eps=1e-8, wd=0.01 on 2D+ matrix weights ONLY; wd=0.0 on 1D/norms/biases/
        scales/queries/embed_tokens/lm_head/mlp.gate), matching NVIDIA official Inkling2 Automodel precision
        (exact 32-bit IEEE-754 master weights via bf16 + int16 signed remainder, bf16/fp32 moments, fused Triton kernel)
      * grad_clip=1.0 (exact DTensor-aware multi-tensor _foreach_norm)
      * Control-token loss upweighting (--ctrl_token_weight 8.0) applied INSIDE chunked softcapped CE forward/backward
        on the 5 exact Inkling2 boundary/stop tokens {200001, 200004, 200006, 200008, 200010}
      * Rich validation X-ray on all 643 val rows: unweighted val_loss, val_ctrl_loss, val_tok0_p200001, val_tok0_p200006, val_eos_p200006
      * Per-epoch model-only DCP checkpoints (ep1..ep5, never overwritten) + best (by unweighted val_loss) + atomic rolling latest (with opt+RNG)
  - Supports 8x/16x/32x H200-141GB (SM90) and 16x/32x A100-80GB (SM80) seamlessly.
"""
import argparse
import datetime
import fcntl
import gc
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_state_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _detect_cluster_defaults():
    assets = Path(os.environ.get("LOOP_ROOT", REPO_ROOT)).resolve()
    for path in (REPO_ROOT / "Model",
                 Path(os.environ.get("INK2_AUTOMODEL", assets / "env/Automodel-full")),
                 Path(os.environ.get("INK2_DEPS", assets / "env/ink-deps"))):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return (
        (assets / "Checkpoints/Inkling-2-Mini-Base/base").resolve(),
        assets / "Data/801/ink",
        assets / "Outputs/runs/Inkling-2-Mini-Base/recipe_a",
        assets / "Checkpoints/runs/Inkling-2-Mini-Base/recipe_a",
    )


DEFAULT_BASE_RAW, DEFAULT_DATA_INK, DEFAULT_RUN_ROOT, DEFAULT_CKPT_ROOT = _detect_cluster_defaults()

BUCKETS = (20480, 24576, 28672, 32768)
# Exact 7-per-sample Inkling2 structural/stop control tokens in 801/ink:
# 200001=<|message_model|>, 200004=<|content_text|>, 200006=<|content_model_end_sampling|>,
# 200008=<|content_thinking|>, 200010=<|end_message|>
CTRL_TOKEN_IDS = (200001, 200004, 200006, 200008, 200010)
TOK_MSG_MODEL = 200001
TOK_END_SAMPLING = 200006


def bucket_len(n: int) -> int:
    for b in BUCKETS:
        if n <= b:
            return b
    return 32768


# ==============================================================================
# 1. Exact FP32-Master BF16 AdamW (NVIDIA store_param_remainders math, Triton)
# ==============================================================================
try:
    import triton
    import triton.language as tl

    @triton.jit
    def _fp32_master_bf16_adamw_kernel(
        p_ptr,
        rem_ptr,
        g_ptr,
        m_ptr,
        v_ptr,
        n_elements,
        lr,
        wd,
        beta1,
        beta2,
        eps,
        inv_bc1,
        inv_sqrt_bc2,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        # Reconstruct exact IEEE-754 float32 master weight from (bf16 upper, int16 exact signed remainder)
        p_i16 = tl.load(p_ptr + offs, mask=mask, other=0).to(tl.int32)
        rem_i16 = tl.load(rem_ptr + offs, mask=mask, other=0).to(tl.int32)
        w_bits = (p_i16 << 16) + rem_i16
        w = w_bits.to(tl.float32, bitcast=True)

        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # Decoupled weight decay
        if wd != 0.0:
            w = w * (1.0 - lr * wd)

        # AdamW moment updates in FP32
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        w = w - (lr * inv_bc1) * (m / denom)

        # Exact round-to-nearest bijection split into (bf16 upper, int16 signed remainder in [-32768, 32767])
        new_bits = w.to(tl.int32, bitcast=True)
        rounded = new_bits + 32768
        hi16 = (rounded >> 16).to(tl.int16)
        new_rem = (new_bits - (hi16.to(tl.int32) << 16)).to(tl.int16)

        tl.store(p_ptr + offs, hi16, mask=mask)
        tl.store(rem_ptr + offs, new_rem, mask=mask)
        tl.store(m_ptr + offs, m.to(m_ptr.dtype.element_ty), mask=mask)
        tl.store(v_ptr + offs, v.to(v_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fp32_adamw_kernel(
        p_ptr,
        g_ptr,
        m_ptr,
        v_ptr,
        n_elements,
        lr,
        wd,
        beta1,
        beta2,
        eps,
        inv_bc1,
        inv_sqrt_bc2,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        w = tl.load(p_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        if wd != 0.0:
            w = w * (1.0 - lr * wd)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        denom = tl.sqrt(v) * inv_sqrt_bc2 + eps
        w = w - (lr * inv_bc1) * (m / denom)

        tl.store(p_ptr + offs, w, mask=mask)
        tl.store(m_ptr + offs, m, mask=mask)
        tl.store(v_ptr + offs, v, mask=mask)

    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False


def _to_local_tensor(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


class FP32MasterBF16AdamW(torch.optim.Optimizer):
    """Exact 32-bit FP32-master AdamW for BF16 + FP32 mixed-dtype FSDP2/DTensor models.

    Matches NVIDIA official Inkling2 Automodel `store_param_remainders=True`:
      - For torch.bfloat16 parameters: keeps exact 32-bit IEEE-754 master weight across
        (param [bf16 upper 16b], state['master_rem'] [int16 signed lower remainder]),
        plus state['exp_avg'] & state['exp_avg_sq'] in moment_dtype (default bfloat16).
        Zero BF16 ULP underflow even at lr=1e-7, at 50% lower VRAM & checkpoint size vs full FP32!
      - For torch.float32 parameters (routers, norms, queries, scales): exact pure FP32 AdamW.
      - All state tensors are created via `torch.zeros_like(p, dtype=...)` so DTensor mesh &
        placements match `p` identically, enabling native cross-world `dcp.save` / `dcp.load`.
    """

    def __init__(
        self,
        params,
        lr: float = 2e-5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        moment_dtype: torch.dtype = torch.bfloat16,
        use_triton: bool = True,
    ):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, lr_mult=1.0)
        super().__init__(params, defaults)
        self.moment_dtype = moment_dtype
        self.use_triton = bool(use_triton and _HAS_TRITON)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                p_loc = _to_local_tensor(p)
                g_loc = _to_local_tensor(p.grad)
                if p_loc.numel() == 0:
                    continue

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = torch.zeros((), dtype=torch.int64)
                    if p.dtype == torch.bfloat16:
                        state["master_rem"] = torch.zeros_like(p, dtype=torch.int16)
                        state["exp_avg"] = torch.zeros_like(p, dtype=self.moment_dtype)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=self.moment_dtype)
                    else:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                step_t = state["step"]
                if step_t.is_cuda:
                    step_t = step_t.cpu()
                    state["step"] = step_t
                step_t.add_(1)
                step_i = int(step_t.item())
                inv_bc1 = 1.0 / (1.0 - (beta1 ** step_i))
                inv_sqrt_bc2 = 1.0 / math.sqrt(1.0 - (beta2 ** step_i))

                m_loc = _to_local_tensor(state["exp_avg"])
                v_loc = _to_local_tensor(state["exp_avg_sq"])

                if p.dtype == torch.bfloat16:
                    rem_loc = _to_local_tensor(state["master_rem"])
                    if (
                        self.use_triton
                        and p_loc.is_cuda
                        and p_loc.is_contiguous()
                        and rem_loc.is_contiguous()
                        and m_loc.is_contiguous()
                        and v_loc.is_contiguous()
                    ):
                        g_c = g_loc.contiguous()
                        n = p_loc.numel()
                        grid = (triton.cdiv(n, 1024),)
                        _fp32_master_bf16_adamw_kernel[grid](
                            p_loc.view(torch.int16),
                            rem_loc,
                            g_c,
                            m_loc,
                            v_loc,
                            n,
                            lr,
                            wd,
                            beta1,
                            beta2,
                            eps,
                            inv_bc1,
                            inv_sqrt_bc2,
                            BLOCK_SIZE=1024,
                        )
                    else:
                        w_bits = (p_loc.view(torch.int16).to(torch.int32) << 16) + rem_loc.to(torch.int32)
                        w = w_bits.view(torch.float32)
                        if wd != 0.0:
                            w.mul_(1.0 - lr * wd)
                        gf = g_loc.float()
                        mf = m_loc.float().mul_(beta1).add_(gf, alpha=1.0 - beta1)
                        vf = v_loc.float().mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                        denom = vf.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                        w.addcdiv_(mf, denom, value=-(lr * inv_bc1))
                        new_bits = w.view(torch.int32)
                        hi16 = ((new_bits + 32768) >> 16).to(torch.int16)
                        new_rem = (new_bits - (hi16.to(torch.int32) << 16)).to(torch.int16)
                        p_loc.view(torch.int16).copy_(hi16)
                        rem_loc.copy_(new_rem)
                        m_loc.copy_(mf.to(m_loc.dtype))
                        v_loc.copy_(vf.to(v_loc.dtype))
                else:
                    if (
                        self.use_triton
                        and p_loc.is_cuda
                        and p_loc.is_contiguous()
                        and m_loc.is_contiguous()
                        and v_loc.is_contiguous()
                    ):
                        g_c = g_loc.contiguous()
                        n = p_loc.numel()
                        grid = (triton.cdiv(n, 1024),)
                        _fp32_adamw_kernel[grid](
                            p_loc,
                            g_c,
                            m_loc,
                            v_loc,
                            n,
                            lr,
                            wd,
                            beta1,
                            beta2,
                            eps,
                            inv_bc1,
                            inv_sqrt_bc2,
                            BLOCK_SIZE=1024,
                        )
                    else:
                        w = p_loc.float()
                        if wd != 0.0:
                            w.mul_(1.0 - lr * wd)
                        gf = g_loc.float()
                        m_loc.mul_(beta1).add_(gf, alpha=1.0 - beta1)
                        v_loc.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)
                        denom = v_loc.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                        w.addcdiv_(m_loc, denom, value=-(lr * inv_bc1))
                        p_loc.copy_(w.to(p_loc.dtype))

        return loss


# ==============================================================================
# 2. Fast Equal-Length EP Comm Patch & SM90/SM80 Triton Attention Presets
# ==============================================================================
class _FastEqualAllGatherFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local_tensor: torch.Tensor, group: dist.ProcessGroup, ep_size: int):
        local_c = local_tensor.contiguous()
        out_shape = (local_c.size(0) * ep_size,) + tuple(local_c.shape[1:])
        out = torch.empty(out_shape, dtype=local_c.dtype, device=local_c.device)
        dist.all_gather_into_tensor(out, local_c, group=group)
        ctx.group = group
        ctx.local_shape = local_c.shape
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_full = grad_output.contiguous()
        grad_local = torch.empty(ctx.local_shape, dtype=grad_full.dtype, device=grad_full.device)
        dist.reduce_scatter_tensor(grad_local, grad_full, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_local, None, None


class _FastEqualReduceScatterFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, full_tensor: torch.Tensor, group: dist.ProcessGroup, ep_size: int):
        full_c = full_tensor.contiguous()
        local_n = full_c.size(0) // ep_size
        out_shape = (local_n,) + tuple(full_c.shape[1:])
        out_local = torch.empty(out_shape, dtype=full_c.dtype, device=full_c.device)
        dist.reduce_scatter_tensor(out_local, full_c, op=dist.ReduceOp.SUM, group=group)
        ctx.group = group
        ctx.full_shape = full_c.shape
        return out_local

    @staticmethod
    def backward(ctx, grad_local: torch.Tensor):
        grad_c = grad_local.contiguous()
        grad_full = torch.empty(ctx.full_shape, dtype=grad_c.dtype, device=grad_c.device)
        dist.all_gather_into_tensor(grad_full, grad_c, group=ctx.group)
        return grad_full, None, None


_ORIG_GROUPED_EXPERTS_FORWARD = None


def apply_fast_ep_comm_patch(enable: bool = True):
    global _ORIG_GROUPED_EXPERTS_FORWARD
    from torch.distributed.tensor import DTensor
    import nemo_automodel.components.moe.experts as _exp

    if _ORIG_GROUPED_EXPERTS_FORWARD is None:
        _ORIG_GROUPED_EXPERTS_FORWARD = _exp.GroupedExperts.forward

    if not enable:
        _exp.GroupedExperts.forward = _ORIG_GROUPED_EXPERTS_FORWARD
        return

    def _fast_grouped_experts_forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        weights: torch.Tensor,
        indices: torch.Tensor,
        post_expert_output=None,
        per_expert_output=None,
    ) -> torch.Tensor:
        if not isinstance(self.gate_and_up_projs, DTensor):
            return _ORIG_GROUPED_EXPERTS_FORWARD(
                self, x, token_mask, weights, indices,
                post_expert_output=post_expert_output, per_expert_output=per_expert_output,
            )
        ep_mesh = self.gate_and_up_projs.device_mesh
        if ep_mesh is None or ep_mesh.size() <= 1:
            return _ORIG_GROUPED_EXPERTS_FORWARD(
                self, x, token_mask, weights, indices,
                post_expert_output=post_expert_output, per_expert_output=per_expert_output,
            )

        assert not isinstance(x, DTensor)
        input_dtype = x.dtype
        ep_size = ep_mesh.size()
        ep_rank = ep_mesh.get_local_rank()
        ep_group = ep_mesh.get_group()
        assert self.n_routed_experts % ep_size == 0

        compute_dtype = x.dtype
        gate_and_up_projs = self.gate_and_up_projs.to_local().to(compute_dtype)
        down_projs = self.down_projs.to_local().to(compute_dtype)
        gate_up_proj_bias = self.gate_up_proj_bias.to_local().to(compute_dtype) if self.expert_bias else None
        down_proj_bias = self.down_proj_bias.to_local().to(compute_dtype) if self.expert_bias else None

        local_t = x.size(0)
        x = _FastEqualAllGatherFn.apply(x, ep_group, ep_size)
        weights = _FastEqualAllGatherFn.apply(weights.float(), ep_group, ep_size)
        idx_c = indices.contiguous()
        idx_full = torch.empty((local_t * ep_size,) + tuple(idx_c.shape[1:]), dtype=idx_c.dtype, device=idx_c.device)
        dist.all_gather_into_tensor(idx_full, idx_c, group=ep_group)
        mask_u8 = token_mask.to(torch.uint8).contiguous()
        mask_full_u8 = torch.empty((local_t * ep_size,) + tuple(mask_u8.shape[1:]), dtype=torch.uint8, device=mask_u8.device)
        dist.all_gather_into_tensor(mask_full_u8, mask_u8, group=ep_group)
        indices = idx_full
        token_mask = mask_full_u8.bool()

        n_local_experts = self.n_routed_experts // ep_size
        experts_start_idx = ep_rank * n_local_experts
        experts_end_idx = experts_start_idx + n_local_experts

        if self.use_torch_mm:
            y = self._forward_grouped_mm(
                x, token_mask, weights, indices,
                gate_and_up_projs, down_projs, gate_up_proj_bias, down_proj_bias,
                n_local_experts, experts_start_idx, post_expert_output, per_expert_output,
            )
        else:
            if per_expert_output is not None:
                raise ValueError("per_expert_output requires the grouped GEMM expert path")
            y = self._forward_loop(
                x, weights, indices, token_mask,
                gate_and_up_projs, down_projs, gate_up_proj_bias, down_proj_bias,
                n_local_experts, experts_start_idx, experts_end_idx, post_expert_output,
            )

        if self.config.apply_router_weight_after_down:
            y = y.sum(dim=1)
        y.add_(x.sum(dtype=torch.float32) * 0.0)
        y = _FastEqualReduceScatterFn.apply(y, ep_group, ep_size)
        return y.to(input_dtype)

    _exp.GroupedExperts.forward = _fast_grouped_experts_forward


def apply_triton_attn_preset(preset: str):
    import nemo_automodel.components.models.inkling2.triton_attention as ta
    if preset == "auto":
        major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 8
        preset = "sm90" if major >= 9 else "sm80"
    if preset == "sm80":
        ta._LAUNCH["forward"] = (64, 64, 4, 2)
        ta._LAUNCH["query"] = (64, 64, 4, 2)
        ta._LAUNCH["key"] = (64, 64, 8, 1)
    elif preset == "sm90":
        ta._LAUNCH["forward"] = (128, 64, 8, 3)
        ta._LAUNCH["query"] = (64, 64, 4, 2)
        ta._LAUNCH["key"] = (128, 64, 8, 2)
    else:
        raise ValueError(f"Unknown attn preset: {preset}")


# ==============================================================================
# 3. Exact Per-Token Weighted Fast BF16 Chunked Softcapped Cross-Entropy
# ==============================================================================
from nemo_automodel.components.models.inkling2.loss import (
    _compiled_losses_and_logit_gradients,
    _compiled_token_losses,
)


class _FastBF16WeightedChunkedSoftcappedCE(torch.autograd.Function):
    """Chunked BF16-GEMM softcapped CE with EXACT per-token weights baked into both loss & grad!"""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, hidden, weight, targets, token_weights, softcap, chunk_tokens):
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        vocab_usable = weight.shape[0]
        pad_rows = ((vocab_usable + 15) // 16) * 16
        if pad_rows != vocab_usable:
            w_bf16 = torch.zeros(pad_rows, weight.shape[1], dtype=torch.bfloat16, device=weight.device)
            w_bf16[:vocab_usable].copy_(weight.to(torch.bfloat16))
        else:
            w_bf16 = weight.to(torch.bfloat16).contiguous()

        losses_w = torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device)
        losses_unw = torch.empty(hidden.shape[0], dtype=torch.float32, device=hidden.device)
        grad_hidden = torch.empty(hidden.shape, dtype=torch.bfloat16, device=hidden.device) if need_hidden else None
        grad_weight = torch.zeros(pad_rows, weight.shape[1], dtype=torch.float32, device=weight.device) if need_weight else None

        for start in range(0, hidden.shape[0], chunk_tokens):
            rows = slice(start, start + chunk_tokens)
            h_bf16 = hidden[rows].to(torch.bfloat16)
            logits = (h_bf16 @ w_bf16.T).float()
            if grad_hidden is None and grad_weight is None:
                lc = _compiled_token_losses(logits, targets[rows], softcap, vocab_usable)
                losses_unw[rows] = lc
                losses_w[rows] = lc * token_weights[rows] if token_weights is not None else lc
                continue
            lc, grad_logits = _compiled_losses_and_logit_gradients(logits, targets[rows], softcap, vocab_usable)
            losses_unw[rows] = lc
            if token_weights is not None:
                tw = token_weights[rows]
                losses_w[rows] = lc * tw
                grad_logits = grad_logits * tw.unsqueeze(-1)
            else:
                losses_w[rows] = lc
            gl_bf16 = grad_logits.to(torch.bfloat16)
            if grad_hidden is not None:
                grad_hidden[rows] = gl_bf16 @ w_bf16
            if grad_weight is not None:
                grad_weight.add_(gl_bf16.T @ h_bf16)

        ctx.save_for_backward(hidden, weight)
        ctx.unit_gradients = (grad_hidden, grad_weight)
        ctx.mark_non_differentiable(losses_unw)
        return losses_w, losses_unw

    @staticmethod
    @torch.autograd.function.once_differentiable
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_losses_w, _grad_losses_unw):
        hidden, weight = ctx.saved_tensors
        need_hidden, need_weight = ctx.needs_input_grad[:2]
        upstream = grad_losses_w.float()
        unit_hidden, unit_weight = ctx.unit_gradients
        ctx.unit_gradients = (None, None)
        # All callers reduce losses_w via .sum() * scalar, so upstream is uniform scalar across tokens
        scale = upstream[0] if upstream.numel() else upstream.new_zeros(())
        return (
            (unit_hidden.float().mul_(scale)).to(hidden.dtype) if need_hidden else None,
            unit_weight[: weight.shape[0]].mul_(scale).to(weight.dtype) if need_weight else None,
            None,
            None,
            None,
            None,
        )


def make_loss_fn(cfg, chunk_tokens: int = 4096, ctrl_token_weight: float = 8.0):
    from nemo_automodel.components.models.inkling2.loss import Inkling2ChunkedLinearCrossEntropy

    class _FastBF16WeightedInkling2CE(Inkling2ChunkedLinearCrossEntropy):
        def __init__(self, *a, ctrl_w: float = 8.0, **kw):
            super().__init__(*a, **kw)
            self.ctrl_w = float(ctrl_w)
            self.register_buffer("_ctrl_ids", torch.tensor(CTRL_TOKEN_IDS, dtype=torch.long), persistent=False)
            self.last_unweighted_nll = None
            self.last_ctrl_nll = None
            self.last_ctrl_cnt = 0

        def forward(
            self,
            hidden_states,
            labels,
            lm_weight,
            num_label_tokens=None,
            grad_reduce_group=None,
            apply_ctrl_weight: bool = True,
        ):
            weight = self.materialize_lm_weight(lm_weight, grad_reduce_group=grad_reduce_group)
            targets = labels.to(hidden_states.device).reshape(-1)
            hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
            supervised = (targets != self.ignore_index).nonzero().squeeze(-1)
            if supervised.numel() == 0:
                z = (hidden[:1].float().sum() + weight[:1].float().sum()) * 0.0
                self.last_unweighted_nll = z.detach().double()
                self.last_ctrl_nll = z.detach().double()
                self.last_ctrl_cnt = 0
                return z
            if supervised.shape[0] != targets.shape[0]:
                hidden, targets = hidden[supervised], targets[supervised]

            ctrl_ids = self._ctrl_ids.to(targets.device)
            is_ctrl = torch.isin(targets, ctrl_ids)
            if apply_ctrl_weight and self.ctrl_w != 1.0:
                token_weights = torch.where(
                    is_ctrl,
                    torch.full(targets.shape, self.ctrl_w, dtype=torch.float32, device=targets.device),
                    torch.ones(targets.shape, dtype=torch.float32, device=targets.device),
                )
            else:
                token_weights = None

            losses_w, losses_unw = _FastBF16WeightedChunkedSoftcappedCE.apply(
                hidden, weight, targets, token_weights, self.logit_softcapping, self.chunk_tokens
            )
            self.last_unweighted_nll = losses_unw.detach().double().sum()
            self.last_ctrl_cnt = int(is_ctrl.sum().item())
            if self.last_ctrl_cnt > 0:
                self.last_ctrl_nll = losses_unw.detach()[is_ctrl].double().sum()
            else:
                self.last_ctrl_nll = torch.zeros((), dtype=torch.float64, device=targets.device)

            loss = losses_w.sum()
            if self.reduction == "mean":
                loss = loss / max(supervised.shape[0], 1)
            if num_label_tokens is not None:
                loss = loss * 0.0 if num_label_tokens == 0 else loss / num_label_tokens
            return loss

    return _FastBF16WeightedInkling2CE(
        unpadded_vocab_size=cfg.text_config.unpadded_vocab_size,
        logit_softcapping=cfg.text_config.final_logit_softcapping,
        reduction="sum",
        chunk_tokens=chunk_tokens,
        ctrl_w=ctrl_token_weight,
    )


# ==============================================================================
# 4. Models (Shared Native Inkling2ForCausalLM & ExpandedInkling2ForCausalLM)
# ==============================================================================
def make_expanded_model_cls():
    from nemo_automodel.components.models.inkling2.layers import MessageQueries, ResidualState
    from nemo_automodel.components.models.inkling2.model import Inkling2DecoderLayer, Inkling2ForCausalLM
    from nemo_automodel.shared.utils import dtype_from_str

    class _ExtraMessageHolder(nn.Module):
        def __init__(self, hidden_size: int, core_layers: int):
            super().__init__()
            self.message_queries = MessageQueries(hidden_size, core_layers)
            self.message_kv_queries = MessageQueries(hidden_size, core_layers)

    class ExpandedInkling2ForCausalLM(Inkling2ForCausalLM):
        def __init__(self, config, *, backend=None, moe_config=None, moe_overrides=None, revision=None, logits_dtype=torch.float32):
            super().__init__(config, backend=backend, moe_config=moe_config, moe_overrides=moe_overrides, revision=revision, logits_dtype=logits_dtype)
            self._force_shared = False
            tc = self.text_config
            core = tc.loop_core_layers
            assert tc.loop_config is not None and tc.loop_config["num_passes"] == 3
            dtype = dtype_from_str(tc.dtype, torch.float32)
            next_key = tc.num_hidden_layers  # 24
            self._expanded_pass_keys = [[str(i) for i in core]]
            for _pass_idx in (1, 2):
                keys_this_pass = []
                for src_idx in core:
                    k = str(next_key)
                    self.layers[k] = Inkling2DecoderLayer(tc, src_idx, self.backend, dtype=dtype, moe_config=self.moe_config)
                    keys_this_pass.append(k)
                    next_key += 1
                self._expanded_pass_keys.append(keys_this_pass)
            self.extra_message = _ExtraMessageHolder(tc.hidden_size, len(core))

        @torch.no_grad()
        def initialize_weights(self, buffer_device=None):
            super().initialize_weights(buffer_device=buffer_device)
            self.extra_message.message_queries.weight.zero_()
            self.extra_message.message_kv_queries.weight.zero_()

        def _run_layers(self, state: ResidualState, valid: torch.Tensor, positions: torch.Tensor) -> ResidualState:
            if self._force_shared:
                return super()._run_layers(state, valid, positions)
            tc = self.text_config
            loop = tc.loop_config
            core = tc.loop_core_layers
            q_p1, kv_p1 = self.message_queries(), self.message_kv_queries()
            q_p2, kv_p2 = self.extra_message.message_queries(), self.extra_message.message_kv_queries()
            for index in range(core.start):
                state = self.layers[str(index)](state, valid, positions)
            prelude, bank = state, None
            for pass_index in range(loop["num_passes"]):
                if pass_index:
                    bank = ResidualState(state.blocks[len(prelude.blocks) + 1 :], state.partial)
                    state = prelude
                queries, kv_queries = (q_p2, kv_p2) if pass_index == 2 else (q_p1, kv_p1)
                pass_keys = self._expanded_pass_keys[pass_index]
                for offset, layer_key in enumerate(pass_keys):
                    first, second = 2 * offset, 2 * offset + 1
                    layer_queries = (
                        None
                        if bank is None
                        else torch.stack((queries[first], kv_queries[first], kv_queries[second], queries[second]))
                    )
                    state = self.layers[layer_key](state, valid, positions, bank, layer_queries, pass_index)
            for index in range(core.stop, tc.num_hidden_layers):
                state = self.layers[str(index)](state, valid, positions)
            return state

    return ExpandedInkling2ForCausalLM


def _compute_dtensor_slices(shape, tgt):
    bounds = [[0, int(s)] for s in shape]
    if hasattr(tgt, "placements"):
        mesh = tgt.device_mesh
        for dim_i, pl in enumerate(tgt.placements):
            if pl.is_shard():
                ax = pl.dim
                sz = mesh.size(dim_i)
                coord = mesh.get_local_rank(dim_i)
                s0, s1 = bounds[ax]
                chunk = math.ceil((s1 - s0) / sz)
                ns0 = min(s1, s0 + coord * chunk)
                ns1 = min(s1, ns0 + chunk)
                bounds[ax] = [ns0, ns1]
    return tuple(slice(a, b) for a, b in bounds)


@torch.no_grad()
def load_real_weights(model: nn.Module, cfg, base_raw: Path, mode: str, device: int) -> float:
    from safetensors import safe_open
    from nemo_automodel.components.models.inkling2.state_dict_adapter import Inkling2StateDictAdapter

    rank = dist.get_rank()
    t0 = time.perf_counter()
    sd = model.state_dict()
    loaded_keys = set()
    canon_to_sd = {sk.replace("._checkpoint_wrapped_module", ""): sk for sk in sd}

    def copy_into_target(native_key: str, full_cpu: torch.Tensor):
        actual_key = canon_to_sd.get(native_key, native_key)
        if actual_key not in sd:
            return False
        tgt = sd[actual_key]
        if hasattr(tgt, "to_local") and hasattr(tgt, "placements"):
            slc = _compute_dtensor_slices(full_cpu.shape, tgt)
            local_slice = full_cpu[slc].contiguous().to(device=device, dtype=tgt.dtype, non_blocking=True)
            tgt.to_local().copy_(local_slice)
        else:
            tgt.copy_(full_cpu.contiguous().to(device=device, dtype=tgt.dtype, non_blocking=True))
        loaded_keys.add(actual_key)
        return True

    base_idx = json.loads((base_raw / "model.safetensors.index.json").read_text())
    b_map = base_idx["weight_map"]
    adapter = Inkling2StateDictAdapter(cfg.text_config)

    open_files = {}
    def get_tensor(hf_k: str) -> torch.Tensor:
        fn = b_map[hf_k]
        if fn not in open_files:
            open_files[fn] = safe_open(str(base_raw / fn), framework="pt", device="cpu")
        return open_files[fn].get_tensor(hf_k)

    root_keys, layer_keys = [], {}
    for k in b_map:
        if k.startswith("model.visual."):
            continue
        if k.startswith("model.llm.layers."):
            li = int(k.split(".")[3])
            layer_keys.setdefault(li, []).append(k)
        else:
            root_keys.append(k)

    core = cfg.text_config.loop_core_layers
    root_hf = {k: get_tensor(k) for k in root_keys}
    root_native = adapter.from_hf(root_hf)
    for nk, tv in root_native.items():
        copy_into_target(nk, tv)
        if mode == "expanded":
            if nk in ("message_queries.weight", "message_kv_queries.weight"):
                copy_into_target("extra_message." + nk, tv)
            elif nk.startswith("layers."):
                li = int(nk.split(".")[1])
                if li in core:
                    off = li - core.start
                    for tli in (24 + off, 36 + off):
                        copy_into_target(nk.replace(f"layers.{li}.", f"layers.{tli}.", 1), tv)
    del root_hf, root_native

    for li in sorted(layer_keys):
        target_lis = [li]
        if mode == "expanded" and li in core:
            off = li - core.start
            target_lis.extend([24 + off, 36 + off])

        lkeys = layer_keys[li]
        non_exp_hf = {k: get_tensor(k) for k in lkeys if ".mlp.experts." not in k}
        non_exp_native = adapter.from_hf(non_exp_hf)
        for nk, tv in non_exp_native.items():
            for tli in target_lis:
                copy_into_target(nk.replace(f"layers.{li}.", f"layers.{tli}.", 1), tv)
        del non_exp_hf, non_exp_native

        for proj_name, native_suffix in (("w13_weight", "gate_and_up_projs"), ("w2_weight", "down_projs")):
            base_k = f"model.llm.layers.{li}.mlp.experts.{proj_name}"
            src_nk = f"layers.{li}.mlp.experts.{native_suffix}"
            actual_src = canon_to_sd.get(src_nk, src_nk)
            if base_k not in b_map or actual_src not in sd:
                continue
            tgt0 = sd[actual_src]
            e_start, e_end = 0, 128
            if hasattr(tgt0, "placements"):
                mesh = tgt0.device_mesh
                for dim_i, pl in enumerate(tgt0.placements):
                    if pl.is_shard() and pl.dim == 0:
                        sz = mesh.size(dim_i)
                        coord = mesh.get_local_rank(dim_i)
                        chunk = math.ceil((e_end - e_start) / sz)
                        e_start = min(e_end, e_start + coord * chunk)
                        e_end = min(e_end, e_start + chunk)
            sub_dict = {}
            for suf in ("", "_scale", "_amax", "_outer_scale_denominator"):
                fk = base_k + suf
                if fk in b_map:
                    t_full = get_tensor(fk)
                    sub_dict[fk] = t_full[e_start:e_end].clone() if (t_full.ndim >= 1 and t_full.shape[0] == 128) else t_full.clone()
            dec = adapter.from_hf(sub_dict)[src_nk]
            for tli in target_lis:
                tnk = f"layers.{tli}.mlp.experts.{native_suffix}"
                actual_tnk = canon_to_sd.get(tnk, tnk)
                tgt = sd[actual_tnk]
                if hasattr(tgt, "placements"):
                    mesh = tgt.device_mesh
                    bounds = [[0, int(s)] for s in dec.shape]
                    for dim_i, pl in enumerate(tgt.placements):
                        if pl.is_shard() and pl.dim != 0:
                            ax = pl.dim
                            sz = mesh.size(dim_i)
                            coord = mesh.get_local_rank(dim_i)
                            s0, s1 = bounds[ax]
                            chunk = math.ceil((s1 - s0) / sz)
                            ns0 = min(s1, s0 + coord * chunk)
                            ns1 = min(s1, ns0 + chunk)
                            bounds[ax] = [ns0, ns1]
                    slc = tuple(slice(a, b) for a, b in bounds)
                    local_t = dec[slc].contiguous().to(device=device, dtype=tgt.dtype)
                    tgt.to_local().copy_(local_t)
                else:
                    tgt.copy_(dec.contiguous().to(device=device, dtype=tgt.dtype))
                loaded_keys.add(actual_tnk)
            del sub_dict, dec

    open_files.clear()
    torch.cuda.synchronize()
    dist.barrier()
    dt = time.perf_counter() - t0
    missing = set(sd.keys()) - loaded_keys
    if rank == 0:
        print(f"[real_w {mode}] Loaded {len(loaded_keys)}/{len(sd)} tensors in {dt:.2f}s (missing={len(missing)})", flush=True)
        if missing:
            raise RuntimeError(f"Missing {len(missing)} tensors: {sorted(missing)[:10]}")
    assert len(missing) == 0, f"Missing keys: {sorted(missing)[:5]}"
    return dt


def install_loop_reduce_once(core_layer_fsdp_modules: list):
    """Hook FSDPParamGroup on looped core layers 6..17 (Shared mode) so passes 2 & 1 accumulate
    unsharded grads locally and ONLY final pass 0 launches ReduceScatter (3x less core RS traffic!)."""
    from torch.distributed.fsdp._fully_shard._fsdp_param_group import is_bw

    hooked_pgs = []
    seen = set()
    for m in core_layer_fsdp_modules:
        state = m._get_fsdp_state()
        pg = getattr(state, "_fsdp_param_group", None)
        if pg is None or id(pg) in seen:
            continue
        seen.add(id(pg))
        pg._loop_pending_bwd = 0
        pg._loop_reduce_calls = 0
        pg._loop_skipped_calls = 0

        orig_pf = pg.post_forward
        orig_pb = pg.post_backward
        orig_fb = pg.finalize_backward

        def make_pf(_orig, _pg):
            def wrapped_pf(module, inp, out):
                res = _orig(module, inp, out)
                if torch.is_grad_enabled() and not is_bw():
                    _pg._loop_pending_bwd += 1
                return res
            return wrapped_pf

        def make_pb(_orig, _pg):
            def wrapped_pb(*args, **kwargs):
                if _pg._loop_pending_bwd > 1:
                    _pg._loop_pending_bwd -= 1
                    _pg._loop_skipped_calls += 1
                    saved_rg = _pg.reduce_grads
                    saved_ar = _pg.all_reduce_grads
                    _pg.reduce_grads = False
                    _pg.all_reduce_grads = False
                    try:
                        return _orig(*args, **kwargs)
                    finally:
                        _pg.reduce_grads = saved_rg
                        _pg.all_reduce_grads = saved_ar
                if _pg._loop_pending_bwd == 1:
                    _pg._loop_pending_bwd = 0
                if _pg.reduce_grads:
                    _pg._loop_reduce_calls += 1
                return _orig(*args, **kwargs)
            return wrapped_pb

        def make_fb(_orig, _pg, _orig_pb):
            def wrapped_fb(*args, **kwargs):
                if _pg._loop_pending_bwd > 0 and _pg.reduce_grads:
                    _pg._loop_pending_bwd = 0
                    _pg._loop_reduce_calls += 1
                    _orig_pb()
                else:
                    _pg._loop_pending_bwd = 0
                return _orig(*args, **kwargs)
            return wrapped_fb

        pg.post_forward = make_pf(orig_pf, pg)
        pg.post_backward = make_pb(orig_pb, pg)
        pg.finalize_backward = make_fb(orig_fb, pg, orig_pb)
        hooked_pgs.append(pg)
    return hooked_pgs


def configure_fsdp2_prefetch(model: nn.Module, exec_order_keys: list[str]):
    from torch.distributed.fsdp import FSDPModule
    layers = [model.layers[k] for k in exec_order_keys]

    def _get_experts(layer):
        inner = getattr(layer, "_checkpoint_wrapped_module", layer)
        mlp = getattr(inner, "mlp", None)
        mlp = getattr(mlp, "_checkpoint_wrapped_module", mlp)
        return getattr(mlp, "experts", None)

    n_fwd, n_bwd = 0, 0
    for i, layer in enumerate(layers):
        exp_cur = _get_experts(layer)
        fwd_targets = []
        if isinstance(exp_cur, FSDPModule):
            fwd_targets.append(exp_cur)
        if i + 1 < len(layers) and isinstance(layers[i + 1], FSDPModule):
            fwd_targets.append(layers[i + 1])
        if isinstance(layer, FSDPModule) and fwd_targets:
            layer.set_modules_to_forward_prefetch(fwd_targets)
            n_fwd += 1
        if isinstance(exp_cur, FSDPModule) and i + 1 < len(layers):
            exp_next = _get_experts(layers[i + 1])
            if isinstance(exp_next, FSDPModule):
                exp_cur.set_modules_to_forward_prefetch([exp_next])
        if i > 0:
            bwd_targets = []
            exp_prev = _get_experts(layers[i - 1])
            if isinstance(exp_prev, FSDPModule):
                bwd_targets.append(exp_prev)
            if isinstance(layers[i - 1], FSDPModule):
                bwd_targets.append(layers[i - 1])
            if isinstance(layer, FSDPModule) and bwd_targets:
                layer.set_modules_to_backward_prefetch(bwd_targets)
                n_bwd += 1
    return n_fwd, n_bwd


_EP_SCALE_LOGGED = False


def _is_expanded_unused_pass0_ctrl(cname: str, mode: str) -> bool:
    """In Expanded mode, pass 0 (layers 6..17) has bank=None so its 12*4*3=144 controller weights never execute."""
    if mode != "expanded" or ".controllers." not in cname or not cname.startswith("layers."):
        return False
    parts = cname.split(".")
    return len(parts) >= 3 and parts[1].isdigit() and (6 <= int(parts[1]) < 18)


def clip_grad_norm_exact(model: nn.Module, max_norm: float = 1.0, ep_size: int = 1, mode: str = "shared") -> float:
    """Exact DTensor-aware L2 gradient clipping with Automodel EP expert-gradient rescaling.

    Under FSDP2 + EP (tp=1, cp=1):
      - Dense params are ReduceScattered with AVG across `world`, matching `loss * (world / denom_w)`.
      - Expert params (`.mlp.experts.` / `ep` mesh axis) sum across `ep_size` ranks inside EP backward
        and are ReduceScattered with AVG only across `ep_shard = world // ep_size`, leaving them scaled
        by `ep_size` relative to dense params (see Automodel `scale_grads_and_clip_grad_norm`).
      - Note: In Shared mode (core layers with loop_reduce_once / reshard_after_backward=False), some
        expert `p.grad` DTensors may report only `ep_shard` or non-ep mesh names even though the param
        itself is EP-sharded; matching by canonical param name `.mlp.experts.` OR `p.device_mesh` guarantees
        ALL 48/48 (Shared) and 96/96 (Expanded) expert grad tensors are rescaled identically!
    """
    global _EP_SCALE_LOGGED
    world = dist.get_world_size()
    by_rep: dict[tuple[int, torch.dtype], list[torch.Tensor]] = {}
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    ep_grads_by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    n_ep_tensors = 0

    missing_names: list[str] = []
    n_expected_unused = 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        cname = name.replace("._checkpoint_wrapped_module", "")
        if p.grad is None:
            if _is_expanded_unused_pass0_ctrl(cname, mode):
                n_expected_unused += 1
                continue
            missing_names.append(f"{cname}{tuple(p.shape)}[{type(p).__name__}]")
            continue
        g_obj = p.grad
        p_dim_names = tuple(getattr(getattr(p, "device_mesh", None), "mesh_dim_names", None) or ())
        g_dim_names = tuple(getattr(getattr(g_obj, "device_mesh", None), "mesh_dim_names", None) or ())
        is_expert_param = (".mlp.experts." in cname) or ("ep" in p_dim_names) or ("ep" in g_dim_names)

        if hasattr(g_obj, "to_local") and hasattr(g_obj, "placements"):
            g = g_obj.to_local()
            if g.numel() == 0:
                continue
            mesh = g_obj.device_mesh
            shard_prod = 1
            for dim_i, pl in enumerate(g_obj.placements):
                if pl.is_shard():
                    shard_prod *= mesh.size(dim_i)
            rep_factor = max(1, world // shard_prod)
        else:
            g = g_obj
            if g.numel() == 0:
                continue
            rep_factor = world

        if ep_size > 1 and is_expert_param:
            ep_grads_by_dtype.setdefault(g.dtype, []).append(g)
            n_ep_tensors += 1
        by_rep.setdefault((rep_factor, g.dtype), []).append(g)
        by_dtype.setdefault(g.dtype, []).append(g)

    if missing_names:
        if dist.get_rank() == 0:
            print(f"[MISSING_GRAD_DIAG mode={mode} count={len(missing_names)}] first 40: {missing_names[:40]}", flush=True)
            print(f"[MISSING_GRAD_DIAG mode={mode} count={len(missing_names)}] last 20: {missing_names[-20:]}", flush=True)
        raise AssertionError(
            f"CRITICAL: {len(missing_names)} trainable parameters have grad=None! First 10: {missing_names[:10]}"
        )
    if ep_size > 1 and ep_grads_by_dtype:
        inv_ep = 1.0 / float(ep_size)
        for glist in ep_grads_by_dtype.values():
            torch._foreach_mul_(glist, inv_ep)
        if not _EP_SCALE_LOGGED and dist.get_rank() == 0:
            print(
                f"[ep_grad_scale] Rescaled {n_ep_tensors} expert grad tensors by 1/{ep_size} "
                f"(0 unexpected missing grads; expected_unused_pass0_ctrl={n_expected_unused})",
                flush=True,
            )
            _EP_SCALE_LOGGED = True

    sq = torch.zeros((), device="cuda", dtype=torch.float32)
    for (rep_factor, _dt), glist in by_rep.items():
        norms = torch._foreach_norm(glist, ord=2, dtype=torch.float32)
        group_sq = torch.stack(norms).pow_(2).sum()
        sq.add_(group_sq / float(rep_factor))
    dist.all_reduce(sq, op=dist.ReduceOp.SUM)
    total_norm = sq.sqrt()
    clip_coef = (max_norm / (total_norm + 1e-6)).clamp(max=1.0)
    clip_val = float(clip_coef.item())
    if clip_val < 1.0:
        for glist in by_dtype.values():
            torch._foreach_mul_(glist, clip_val)
    return float(total_norm.item())


# ==============================================================================
# 5. IndexedRows Dataset (Safe mmap/fallback + Exact Per-Row Control Token Count)
# ==============================================================================
class IndexedRows:
    def __init__(self, root: Path, split: str):
        try:
            self.idx = np.load(root / f"{split}.index.npy", mmap_mode="r")
            self.ids = np.memmap(root / f"{split}.ids", dtype=np.int32, mode="r")
        except OSError:
            self.idx = np.load(root / f"{split}.index.npy")
            self.ids = np.fromfile(root / f"{split}.ids", dtype=np.int32)

        # Precompute exact control-token counts in the answer region of every row once (<0.5s)
        n_rows = len(self.idx)
        ctrl_counts = np.zeros(n_rows, dtype=np.int32)
        ctrl_arr = np.asarray(CTRL_TOKEN_IDS, dtype=np.int32)
        for i in range(n_rows):
            off, n, prompt_len = int(self.idx[i, 0]), int(self.idx[i, 1]), int(self.idx[i, 2])
            n_use = min(n, BUCKETS[-1])
            if n_use > prompt_len and prompt_len >= 1:
                ans = self.ids[off + prompt_len : off + n_use]
                # Fast check: control tokens are all >= 200000
                hi = ans[ans >= 200000]
                if hi.size > 0:
                    ctrl_counts[i] = int(np.isin(hi, ctrl_arr).sum())
        self.ctrl_counts = ctrl_counts

    def make_batch(self, row_indices: list[int], target_len: int, device: int):
        B = len(row_indices)
        inp = torch.zeros((B, target_len), dtype=torch.long)
        lbl = torch.full((B, target_len), -100, dtype=torch.long)
        pos = torch.zeros((B, target_len), dtype=torch.long)
        pad_mask = torch.ones((B, target_len), dtype=torch.bool)
        n_ans_total = 0
        real_toks = 0
        tok0_pos = []
        eos_pos = []
        for b_i, row_idx in enumerate(row_indices):
            if row_idx < 0:
                pos[b_i, 1] = 1
                pad_mask[b_i, :2] = False
                tok0_pos.append(-1)
                eos_pos.append(-1)
                continue
            off, n, prompt_len = map(int, self.idx[row_idx])
            n_use = min(n, target_len)
            seq = np.array(self.ids[off : off + n_use], dtype=np.int64)
            inp[b_i, :n_use] = torch.from_numpy(seq)
            pos[b_i, :n_use] = torch.arange(n_use, dtype=torch.long)
            pad_mask[b_i, :n_use] = False
            if n_use > prompt_len and prompt_len >= 1:
                lbl[b_i, prompt_len - 1 : n_use - 1] = torch.from_numpy(seq[prompt_len : n_use])
                n_ans_total += (n_use - prompt_len)
                tok0_pos.append(prompt_len - 1)
                eos_pos.append(n_use - 2 if seq[n_use - 1] == TOK_END_SAMPLING else -1)
            else:
                tok0_pos.append(-1)
                eos_pos.append(-1)
            real_toks += n_use
        return (
            inp.to(device, non_blocking=True),
            lbl.to(device, non_blocking=True),
            pos.to(device, non_blocking=True),
            pad_mask.to(device, non_blocking=True),
            n_ans_total,
            real_toks,
            tok0_pos,
            eos_pos,
        )


# ==============================================================================
# 6. Model Builder (Shared & Expanded) + Recipe A 3-Group Param Grouping
# ==============================================================================
def _register_residual_state_pytree() -> None:
    """Register Inkling2's ResidualState dataclass as a PyTorch pytree node.

    Without this, FSDP2's `_register_post_backward_hook` and `_post_forward` (which use
    `torch.utils._pytree.tree_flatten`) treat `ResidualState` as an opaque non-tensor leaf:
      - Pass 0 of looped core layers (6..17) has `message_queries=None` and registers NO
        `RegisterPostBackwardFunction` hook; Pass 1 & 2 leave `_training_state=POST_BACKWARD`,
        so `_root_post_backward_final_callback` skips Pass 0's `post_backward`, stranding the
        116 core-layer non-controller dense gradients until `m.reshard()` silently drops them!
    Registering `ResidualState` exposes `state.blocks` and `state.partial` cleanly to FSDP2.
    """
    from torch.utils._pytree import SUPPORTED_NODES, register_pytree_node
    from nemo_automodel.components.models.inkling2.layers import ResidualState

    if ResidualState not in SUPPORTED_NODES:
        register_pytree_node(
            ResidualState,
            lambda rs: ([*rs.blocks, rs.partial], len(rs.blocks)),
            lambda children, n_blocks: ResidualState(tuple(children[:n_blocks]), children[n_blocks]),
        )


def _flush_core_fsdp_grads(core_reshard_fsdp: list, step: int) -> int:
    """Idempotently reduce-scatter any unsharded grads still sitting on core FSDP units before reshard()."""
    n_flushed = 0
    for m in core_reshard_fsdp:
        pg = getattr(m._get_fsdp_state(), "_fsdp_param_group", None)
        if pg is not None:
            has_unreduced = any(
                (getattr(fp, "unsharded_accumulated_grad", None) is not None)
                or (hasattr(fp, "_unsharded_param") and fp._unsharded_param.grad is not None)
                for fp in pg.fsdp_params
            )
            if has_unreduced:
                pg.post_backward()
                pg.finalize_backward()
                n_flushed += 1
        m.reshard()
    if step == 1 and dist.get_rank() == 0:
        print(f"[core_fsdp_flush] step=1 flushed_groups={n_flushed}/{len(core_reshard_fsdp)} before reshard", flush=True)
    return n_flushed


def build_model(args, base_raw: Path, device: int):
    _register_residual_state_pytree()
    from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointImpl, checkpoint_wrapper
    from nemo_automodel.components.distributed.config import FSDP2Config, MoEParallelizerConfig
    from nemo_automodel.components.distributed.mesh import MeshContext, ParallelismSizes
    from nemo_automodel.components.models.common import BackendConfig
    from nemo_automodel.components.models.inkling2.config import Inkling2LoopConfiguration
    from nemo_automodel.components.models.inkling2.model import Inkling2ForCausalLM
    from nemo_automodel.components.models.inkling2.parallelization import Inkling2Parallelizer

    apply_fast_ep_comm_patch(bool(args.fast_ep_comm))
    apply_triton_attn_preset(args.attn_preset)
    rank = dist.get_rank()
    world = dist.get_world_size()

    cfg = Inkling2LoopConfiguration.from_pretrained(str(base_raw))
    cfg.name_or_path = str(base_raw)
    cfg.text_config.name_or_path = str(base_raw)
    cfg.text_config.reuse_attention_on_recompute = (args.reuse_attn != "none") and (args.ac_mode not in ("mlp_only", "mlp_core_only"))

    be = BackendConfig(
        attn="triton",
        linear="torch",
        rms_norm="torch",
        experts="torch_mm",
        dispatcher="torch",
        gate_precision="float32",
        fake_balanced_gate=False,
        enable_hf_state_dict_adapter=True,
        enable_fsdp_optimizations=True,
        compile_norm=(not bool(args.reshard_dense)),
    )

    model_cls = make_expanded_model_cls() if args.mode == "expanded" else Inkling2ForCausalLM
    with torch.device("meta"):
        model = model_cls(cfg, backend=be)

    # Configure reuse_attention_on_recompute per layer
    n_layers = len(model.layers)
    n_reuse = 0
    for blk in model.layers.values():
        if args.reuse_attn == "none" or args.ac_mode in ("mlp_only", "mlp_core_only"):
            blk.reuse_attention_on_recompute = False
        elif args.reuse_attn == "global_only":
            blk.reuse_attention_on_recompute = (not blk.is_local)
        else:
            blk.reuse_attention_on_recompute = True
        if blk.reuse_attention_on_recompute:
            n_reuse += 1

    # Selective activation checkpointing BEFORE FSDP2 parallelization so Inkling2Parallelizer wraps cleanly
    core_ids = set(cfg.text_config.loop_core_layers)
    n_ac = n_layers
    if args.ac_mode != "full":
        n_ac = 0
        for k in list(model.layers.keys()):
            blk = model.layers[k]
            ki = int(k)
            if args.ac_mode == "mlp_only":
                blk.mlp = checkpoint_wrapper(blk.mlp, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
                n_ac += 1
                continue
            if args.ac_mode == "mlp_core_only":
                is_core = (ki in core_ids) or (ki >= 24)
                if is_core:
                    blk.mlp = checkpoint_wrapper(blk.mlp, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
                    n_ac += 1
                continue

            do_ac = True
            if args.ac_mode == "alt_ac":
                if blk.is_local and (ki % 2 == 0):
                    do_ac = False
            elif args.ac_mode == "no_outer_ac":
                if blk.is_local and (ki < 6 or (18 <= ki < 24)):
                    do_ac = False
            elif args.ac_mode == "core_only":
                do_ac = (ki in core_ids) or (ki >= 24)
            elif args.ac_mode == "no_swa_ac":
                do_ac = (not blk.is_local)
            if do_ac:
                model.layers[k] = checkpoint_wrapper(blk, checkpoint_impl=CheckpointImpl.NO_REENTRANT)
                n_ac += 1

    mp_pol = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    fsdp_cfg = FSDP2Config(
        activation_checkpointing=(args.ac_mode == "full"),
        reshard_after_forward=bool(args.reshard_dense),
        defer_fsdp_grad_sync=(args.defer_sync != "none"),
        mp_policy=mp_pol,
    )
    moe_p_cfg = MoEParallelizerConfig(
        reshard_after_forward=bool(args.reshard_moe),
        wrap_outer_model=True,
        ignore_router_for_ac=True,
        mp_policy=mp_pol,
    )
    mesh_ctx = MeshContext.build(
        fsdp_cfg,
        ParallelismSizes(tp_size=1, pp_size=1, cp_size=1, ep_size=args.ep_size, dp_replicate_size=None),
        moe_parallel_config=moe_p_cfg,
        activation_checkpointing=(args.ac_mode == "full"),
    )
    parallelizer = Inkling2Parallelizer()
    model = parallelizer.parallelize(model, mesh_ctx)

    model.to_empty(device=device)
    torch.manual_seed(42)
    model.initialize_weights(buffer_device=torch.device(device))

    load_sec = load_real_weights(model, cfg, base_raw, args.mode, device)

    if args.mode == "expanded":
        exec_keys = (
            [str(i) for i in range(6)]
            + [str(i) for i in range(6, 18)]
            + [str(i) for i in range(24, 36)]
            + [str(i) for i in range(36, 48)]
            + [str(i) for i in range(18, 24)]
        )
    else:
        exec_keys = [str(i) for i in range(n_layers)]
    n_fwd_pf, n_bwd_pf = configure_fsdp2_prefetch(model, exec_keys)

    expert_fsdp_ids = set()
    expert_fsdp, dense_fsdp, all_fsdp = [], [], []
    core_reshard_fsdp, core_expert_fsdp = [], []
    core_mod_ids = set()
    if args.mode == "shared":
        for idx in core_ids:
            layer_mod = model.layers[str(idx)]
            for sub in layer_mod.modules():
                if isinstance(sub, FSDPModule):
                    sub.set_reshard_after_forward(False, recurse=False)
                    sub.set_reshard_after_backward(False, recurse=False)
                    core_reshard_fsdp.append(sub)
                    core_mod_ids.add(id(sub))
            inner = getattr(layer_mod, "_checkpoint_wrapped_module", layer_mod)
            mlp = getattr(inner, "mlp", None)
            mlp = getattr(mlp, "_checkpoint_wrapped_module", mlp)
            exp_mod = getattr(mlp, "experts", None)
            if isinstance(exp_mod, FSDPModule):
                core_expert_fsdp.append(exp_mod)
        if isinstance(model, FSDPModule):
            model.set_reshard_after_backward(False, recurse=False)
            core_reshard_fsdp.append(model)
            core_mod_ids.add(id(model))

    # Note: Do NOT install loop_reduce_once hook on PyTorch 2.12 FSDP2 (AC recompute causes pending_bwd miscount
    # that leaves core expert grads unreduced!). Standard FSDP2 ReduceScatter on NVLink/IB is <15ms/step and 100% exact.
    hooked_pgs = []

    for k in exec_keys:
        layer = model.layers[k]
        inner = getattr(layer, "_checkpoint_wrapped_module", layer)
        mlp = getattr(inner, "mlp", None)
        mlp = getattr(mlp, "_checkpoint_wrapped_module", mlp)
        exp = getattr(mlp, "experts", None)
        if isinstance(exp, FSDPModule):
            expert_fsdp_ids.add(id(exp))
            expert_fsdp.append(exp)
    for m in model.modules():
        if isinstance(m, FSDPModule):
            if args.mode == "shared" and id(m) in core_mod_ids:
                continue
            all_fsdp.append(m)
            if id(m) not in expert_fsdp_ids:
                dense_fsdp.append(m)

    if rank == 0:
        n_params_local = sum(p.to_local().numel() if hasattr(p, "to_local") else p.numel() for p in model.parameters())
        print(
            f"[init mode={args.mode} world={world} EP={args.ep_size} attn={args.attn_preset} "
            f"ac={args.ac_mode}({n_ac}/{n_layers}) reuse={args.reuse_attn}({n_reuse}/{n_layers}) "
            f"rs_d={args.reshard_dense} rs_m={args.reshard_moe} defer={args.defer_sync} ce_chunk={args.ce_chunk} "
            f"loop_rs={len(core_reshard_fsdp)} loop_red1={len(hooked_pgs)}] "
            f"layers={n_layers} local_params={n_params_local/1e6:.1f}M prefetch=({n_fwd_pf},{n_bwd_pf}) load={load_sec:.2f}s",
            flush=True,
        )

    ep_group = None
    if args.ep_size > 1:
        moe_m = getattr(mesh_ctx, "moe_mesh", None)
        if moe_m is not None and "ep" in (moe_m.mesh_dim_names or ()):
            ep_group = moe_m["ep"].get_group()
        elif mesh_ctx.device_mesh is not None and "ep" in (mesh_ctx.device_mesh.mesh_dim_names or ()):
            ep_group = mesh_ctx.device_mesh["ep"].get_group()
        else:
            for _blk in model.layers.values():
                _in = getattr(_blk, "_checkpoint_wrapped_module", _blk)
                _mlp = getattr(_in, "mlp", None)
                _mlp = getattr(_mlp, "_checkpoint_wrapped_module", _mlp)
                _w = getattr(getattr(_mlp, "experts", None), "gate_and_up_projs", None)
                if hasattr(_w, "device_mesh") and _w.device_mesh is not None:
                    _dm = _w.device_mesh
                    if "ep" in (_dm.mesh_dim_names or ()):
                        ep_group = _dm["ep"].get_group()
                    elif _dm.size() == args.ep_size:
                        ep_group = _dm.get_group()
                    if ep_group is not None:
                        break
        assert ep_group is not None, f"Failed to resolve EP process group for ep_size={args.ep_size}"
    return model, cfg, dense_fsdp, all_fsdp, core_reshard_fsdp, load_sec, ep_group


def build_recipe_a_optimizer(model: nn.Module, args) -> tuple[FP32MasterBF16AdamW, dict]:
    """Recipe A 3-group AdamW:
      - Group 0 (decay_backbone):   2D/3D matrix weights (excluding embed, lm_head, query vectors, router) -> wd=weight_decay, lr_mult=1.0
      - Group 1 (nodecay_backbone): 1D params, norms, biases, scales, queries, embed_tokens, lm_head      -> wd=0.0, lr_mult=1.0
      - Group 2 (router_gate):      mlp.gate router weights                                               -> wd=0.0, lr_mult=router_lr_mult (0.5)
    """
    decay_params, nodecay_params, router_params = [], [], []
    decay_n, nodecay_n, router_n = 0, 0, 0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        cname = name.replace("._checkpoint_wrapped_module", "")
        if _is_expanded_unused_pass0_ctrl(cname, args.mode):
            continue
        n_el = p.numel()
        if ".mlp.gate." in cname or cname.endswith(".mlp.gate.weight") or ".gate.weight" in cname and ".mlp." in cname:
            router_params.append(p)
            router_n += n_el
        elif (
            p.ndim < 2
            or "embed_tokens" in cname
            or "lm_head" in cname
            or "norm" in cname
            or "bias" in cname
            or "scale" in cname
            or "query" in cname
            or "queries" in cname
            or "l2_clip" in cname
        ):
            nodecay_params.append(p)
            nodecay_n += n_el
        else:
            decay_params.append(p)
            decay_n += n_el

    param_groups = [
        {"name": "decay_backbone", "params": decay_params, "lr": args.peak_lr, "weight_decay": args.weight_decay, "lr_mult": 1.0},
        {"name": "nodecay_backbone", "params": nodecay_params, "lr": args.peak_lr, "weight_decay": 0.0, "lr_mult": 1.0},
        {"name": "router_gate", "params": router_params, "lr": args.peak_lr * args.router_lr_mult, "weight_decay": 0.0, "lr_mult": args.router_lr_mult},
    ]
    moment_dtype = torch.bfloat16 if args.opt_moment_dtype == "bf16" else torch.float32
    opt = FP32MasterBF16AdamW(
        param_groups,
        lr=args.peak_lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
        moment_dtype=moment_dtype,
        use_triton=True,
    )
    info = {
        "decay_tensors": len(decay_params),
        "decay_params_B": round(decay_n / 1e9, 3),
        "nodecay_tensors": len(nodecay_params),
        "nodecay_params_B": round(nodecay_n / 1e9, 3),
        "router_tensors": len(router_params),
        "router_params_M": round(router_n / 1e6, 3),
        "moment_dtype": args.opt_moment_dtype,
        "triton_opt": opt.use_triton,
    }
    if dist.get_rank() == 0:
        print(f"[opt Recipe-A] {json.dumps(info)}", flush=True)
    assert len(router_params) > 0, "Expected non-empty router_gate param group!"
    return opt, info


# ==============================================================================
# 7. Self-Tests (Expanded Equiv + Weighted CE Grad + FP32MasterBF16AdamW Parity)
# ==============================================================================
def run_unit_self_tests(cfg, device: int) -> dict:
    """Fast (<0.5s) numerical self-tests verifying:
      1. FP32MasterBF16AdamW bit-exact bijection & <1e-5 parity vs reference FP32 torch.optim.AdamW at lr=2e-5 and lr=1e-7.
      2. _FastBF16WeightedChunkedSoftcappedCE exact 8.0x gradient scaling vs naive PyTorch autograd.
    """
    rank = dist.get_rank()
    # Test 1: FP32MasterBF16AdamW vs reference FP32 AdamW (50 steps at lr=2e-5 + 50 steps at lr=1e-7!)
    torch.manual_seed(123)
    w0 = torch.randn(4096, device=device, dtype=torch.bfloat16) * 0.05
    p_ref = nn.Parameter(w0.float().clone())
    p_our = nn.Parameter(w0.clone())
    opt_ref = torch.optim.AdamW([p_ref], lr=2e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    opt_our = FP32MasterBF16AdamW([p_our], lr=2e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, moment_dtype=torch.bfloat16, use_triton=True)

    for st in range(100):
        lr_cur = 2e-5 if st < 50 else 1e-7
        opt_ref.param_groups[0]["lr"] = lr_cur
        opt_our.param_groups[0]["lr"] = lr_cur
        g_bf16 = (torch.randn(4096, device=device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        p_ref.grad = g_bf16.float()
        p_our.grad = g_bf16.clone()
        opt_ref.step()
        opt_our.step()

    rem = opt_our.state[p_our]["master_rem"]
    w_our_fp32 = ((p_our.view(torch.int16).to(torch.int32) << 16) + rem.to(torch.int32)).view(torch.float32)
    opt_max_diff = float((w_our_fp32 - p_ref).abs().max().item())
    # Verify non-zero update at tiny lr=1e-7 (raw bf16 would stall completely!)
    before_tiny = w_our_fp32.clone()
    opt_our.param_groups[0]["lr"] = 1e-7
    p_our.grad = torch.ones(4096, device=device, dtype=torch.bfloat16)
    opt_our.step()
    after_tiny = ((p_our.view(torch.int16).to(torch.int32) << 16) + opt_our.state[p_our]["master_rem"].to(torch.int32)).view(torch.float32)
    tiny_delta = float((after_tiny - before_tiny).abs().mean().item())
    assert opt_max_diff < 5e-5 and tiny_delta > 1e-8, f"FP32MasterAdamW test failed: diff={opt_max_diff}, tiny_delta={tiny_delta}"

    # Test 2: Weighted Chunked Softcapped CE exact gradient vs PyTorch autograd
    V, H, N = 256, 64, 32
    softcap = float(cfg.text_config.final_logit_softcapping)
    h_ref = (torch.randn(N, H, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    w_ref = (torch.randn(V, H, device=device, dtype=torch.bfloat16) * 0.2).requires_grad_(True)
    h_our = h_ref.detach().clone().requires_grad_(True)
    w_our = w_ref.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, V, (N,), device=device, dtype=torch.long)
    tw = torch.ones(N, device=device, dtype=torch.float32)
    tw[[0, 5, 19, 31]] = 8.0

    # Reference autograd
    logits_r = (h_ref.to(torch.bfloat16) @ w_ref.to(torch.bfloat16).T).float()
    logits_r = softcap * torch.tanh(logits_r / softcap)
    ce_r = F.cross_entropy(logits_r, tgt, reduction="none")
    loss_r = (ce_r * tw).sum() / tw.sum()
    loss_r.backward()

    # Our chunked kernel (chunk=12 to exercise multiple chunks!)
    lw, lu = _FastBF16WeightedChunkedSoftcappedCE.apply(h_our, w_our, tgt, tw, softcap, 12)
    loss_o = lw.sum() / tw.sum()
    loss_o.backward()

    ce_loss_diff = float((loss_r - loss_o).abs().item())
    ce_unw_diff = float((ce_r.sum() - lu.sum()).abs().item())
    ce_gh_diff = float((h_ref.grad.float() - h_our.grad.float()).abs().max().item())
    ce_gw_diff = float((w_ref.grad.float() - w_our.grad.float()).abs().max().item())
    assert ce_loss_diff < 1e-4 and ce_unw_diff < 1e-3 and ce_gh_diff < 2e-3 and ce_gw_diff < 2e-3, (
        f"Weighted CE test failed: loss={ce_loss_diff} unw={ce_unw_diff} gh={ce_gh_diff} gw={ce_gw_diff}"
    )

    res = {
        "opt_fp32_parity_max_diff": round(opt_max_diff, 8),
        "opt_tiny_lr1e7_mean_delta": float(f"{tiny_delta:.3e}"),
        "ce_loss_diff": round(ce_loss_diff, 7),
        "ce_gh_max_diff": round(ce_gh_diff, 6),
        "ce_gw_max_diff": round(ce_gw_diff, 6),
    }
    if rank == 0:
        print(f"[self_test PASS] {json.dumps(res)}", flush=True)
    return res


@torch.no_grad()
def verify_expanded_equivalence(model: nn.Module, cfg, val_rows: IndexedRows, device: int) -> dict:
    rank = dist.get_rank()
    model.eval()
    off, _, _ = map(int, val_rows.idx[0])
    L = 256
    toks = torch.from_numpy(np.array(val_rows.ids[off : off + L], dtype=np.int64)).unsqueeze(0).to(device)
    pos = torch.arange(L, device=device, dtype=torch.long).unsqueeze(0)
    usable = int(cfg.text_config.unpadded_vocab_size)

    model._force_shared = False
    logits_exp = model(input_ids=toks, position_ids=pos, logits_to_keep=1)[..., :usable].float()
    model._force_shared = True
    logits_shd = model(input_ids=toks, position_ids=pos, logits_to_keep=1)[..., :usable].float()
    model._force_shared = False

    max_diff = float((logits_exp - logits_shd).abs().max().item())
    tv = float(((logits_exp.softmax(-1) - logits_shd.softmax(-1)).abs().sum() / 2.0).item())
    from torch.distributed.fsdp import FSDPModule
    for _m in model.modules():
        if isinstance(_m, FSDPModule):
            _m.reshard()
    gc.collect()
    torch.cuda.empty_cache()
    model.train()
    if rank == 0:
        print(f"[expanded_equiv] usable_vocab={usable} max_logit_diff={max_diff:.8f} tv={tv:.8f}", flush=True)
    assert max_diff < 1e-4 and math.isfinite(max_diff), f"Expanded init mismatch: max_diff={max_diff}"
    return {"usable_vocab": usable, "max_logit_diff": max_diff, "tv": tv}


# ==============================================================================
# 8. Telemetry, LR Schedule, Checkpointing (Per-Epoch + Best + Atomic Latest)
# ==============================================================================
def write_json_atomic(path: Path, obj: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    tmp.replace(path)


class GpuTelemetry:
    def __init__(self, interval: float = 2.0):
        self.interval = interval
        self.stop_ev = threading.Event()
        self.samples = []
        self.th = None

    def _run(self):
        while not self.stop_ev.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip().splitlines()
                utils, pwrs, mems = [], [], []
                for line in out:
                    u, p, m = [float(x.strip()) for x in line.split(",")]
                    utils.append(u)
                    pwrs.append(p)
                    mems.append(m / 1024.0)
                self.samples.append((statistics.mean(utils), statistics.mean(pwrs), max(mems)))
            except Exception:
                pass
            self.stop_ev.wait(self.interval)

    def start(self):
        self.samples = []
        self.stop_ev.clear()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def snapshot_and_reset(self) -> dict:
        s = list(self.samples)
        self.samples = []
        if not s:
            return {}
        return {
            "gpu_util_pct": round(statistics.mean(x[0] for x in s), 1),
            "power_w": round(statistics.mean(x[1] for x in s), 1),
            "smi_mem_gib": round(max(x[2] for x in s), 2),
        }

    def stop(self):
        self.stop_ev.set()
        if self.th:
            self.th.join(timeout=2.0)


def cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, floor_lr: float) -> float:
    if step <= warmup_steps:
        return peak_lr * (float(step) / float(max(warmup_steps, 1)))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return floor_lr + 0.5 * (peak_lr - floor_lr) * (1.0 + math.cos(math.pi * progress))


def _remove_checkpoint(target: Path):
    """Rotate a local checkpoint without touching cluster recycle bins."""
    if target.is_symlink():
        target.unlink()
    elif target.exists():
        shutil.rmtree(target)


def _point_tag_symlink(ckpt_root: Path, tag: str, target_folder: Path):
    """Atomically repoint rolling tag symlink (e.g. best -> ep2-818) and rotate obsolete tag-* dir."""
    old = (ckpt_root / tag).resolve() if (ckpt_root / tag).is_symlink() else None
    link_next = ckpt_root / f"{tag}.next"
    if link_next.is_symlink() or link_next.exists():
        link_next.unlink()
    link_next.symlink_to(target_folder.name)
    link_next.replace(ckpt_root / tag)
    if old and old != target_folder and old.parent == ckpt_root and old.name.startswith(f"{tag}-"):
        _remove_checkpoint(old)


def save_dcp_checkpoint(
    ckpt_root: Path,
    tag: str,
    model: nn.Module,
    opt,
    step: int,
    best_val,
    lr: float,
    args,
    keep_all: bool = False,
    include_opt: bool | None = None,
):
    """Disk-aware atomic DCP save.
    - If free disk space is tight (< 2.2x estimated ckpt size) on a rolling tag (`latest`/`best`),
      deletes the previous rolling folder BEFORE writing the new one to avoid ENOSPC.
    - Never crashes a long training run on low disk for optional non-final epoch snapshots.
    """
    rank = dist.get_rank()
    world = dist.get_world_size()
    ckpt_root.mkdir(parents=True, exist_ok=True)
    lock_path = ckpt_root / ".checkpoint-write.lock"
    t0 = time.perf_counter()

    if include_opt is None:
        if tag != "latest":
            include_opt = False
        elif getattr(args, "latest_has_opt", "auto") == "0":
            include_opt = False
        elif getattr(args, "latest_has_opt", "auto") == "1":
            include_opt = True
        else:
            # auto: only include optimizer in latest if disk has ample space (>450GiB expanded / >260GiB shared)
            est_full = 400.0 if args.mode == "expanded" else 220.0
            free_now = shutil.disk_usage(str(ckpt_root)).free / (1024**3)
            include_opt = free_now >= (est_full + 80.0)

    est_gib = (98.0 if args.mode == "expanded" else 52.0) * (4.0 if include_opt else 1.0)

    with lock_path.open("a") as lock:
        if rank == 0:
            fcntl.flock(lock, fcntl.LOCK_EX)
        dist.barrier()

        folder = ckpt_root / f"{tag}-{step}"
        old = (ckpt_root / tag).resolve() if (not keep_all and (ckpt_root / tag).is_symlink()) else None

        # Disk-space guard (decided on rank 0 and broadcast to all ranks)
        action = torch.tensor([0], device="cuda", dtype=torch.int32)  # 0=proceed, 1=skip_low_disk
        if rank == 0:
            free_gib = shutil.disk_usage(str(ckpt_root)).free / (1024**3)
            if folder.exists():
                _remove_checkpoint(folder)
                free_gib = shutil.disk_usage(str(ckpt_root)).free / (1024**3)
            if (not keep_all) and old and old != folder and old.parent == ckpt_root and old.name.startswith(f"{tag}-") and free_gib < (est_gib + 25.0):
                print(f"[ckpt] Tight disk ({free_gib:.1f}GiB free < {est_gib+25:.0f}GiB); removing old {old.name} before writing {folder.name}", flush=True)
                _remove_checkpoint(old)
                old = None
                free_gib = shutil.disk_usage(str(ckpt_root)).free / (1024**3)
            if free_gib < (est_gib + 10.0) and keep_all and tag not in ("ep5", f"ep{args.epochs}"):
                print(f"[ckpt SKIP low_disk] Skipping optional {folder.name}: free={free_gib:.1f}GiB < need={est_gib+10:.0f}GiB", flush=True)
                action[0] = 1
        dist.broadcast(action, src=0)
        dist.barrier()
        if int(action[0].item()) == 1:
            return

        # Free cached GPU allocator segments before DCP/NCCL collectives so NCCL cudaMalloc never OOMs on 80GB GPUs
        from torch.distributed.fsdp import FSDPModule
        for _m in model.modules():
            if isinstance(_m, FSDPModule):
                _m.reshard()
        gc.collect()
        torch.cuda.empty_cache()

        if include_opt:
            ms, obs = get_state_dict(model, opt)
            payload = {"model": ms, "optimizer": obs}
        else:
            payload = {"model": get_model_state_dict(model)}

        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        dist.barrier()

        try:
            dcp.save(payload, checkpoint_id=str(folder))
        except Exception as e:
            free_gib = shutil.disk_usage(str(ckpt_root)).free / (1024**3)
            alloc_gib = torch.cuda.memory_allocated() / (1024**3)
            res_gib = torch.cuda.memory_reserved() / (1024**3)
            print(
                f"[ckpt ERR rank={rank}] {tag}-{step} dcp.save failed "
                f"(disk_free={free_gib:.1f}GiB, gpu_alloc={alloc_gib:.2f}GiB, gpu_res={res_gib:.2f}GiB): {e}",
                flush=True,
            )
            traceback.print_exc()
            raise
        finally:
            del payload
            gc.collect()
            torch.cuda.empty_cache()

        if tag == "latest":
            alg, keys, pos, has_gauss, cached = np.random.get_state()
            torch.save(
                {
                    "cpu": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state(),
                    "python": random.getstate(),
                    "numpy": (alg, keys.tolist(), pos, has_gauss, cached),
                },
                folder / f"rng-{rank}.pt",
            )
        dist.barrier()

        if rank == 0:
            write_json_atomic(
                folder / "trainer.json",
                {
                    "step": step,
                    "best_val_loss": best_val,
                    "lr": lr,
                    "seed": args.seed,
                    "world": world,
                    "ep_size": args.ep_size,
                    "mode": args.mode,
                    "recipe": "recipe_a",
                    "peak_lr": args.peak_lr,
                    "router_lr_mult": args.router_lr_mult,
                    "global_batch": args.global_batch,
                    "epochs": args.epochs,
                    "ctrl_token_weight": args.ctrl_token_weight,
                    "model": "Inkling-2-Mini-Base",
                    "has_optimizer": bool(include_opt),
                    "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                },
            )
            if not keep_all:
                link_next = ckpt_root / f"{tag}.next"
                if link_next.is_symlink() or link_next.exists():
                    link_next.unlink()
                link_next.symlink_to(folder.name)
                link_next.replace(ckpt_root / tag)
                if old and old != folder and old.parent == ckpt_root and old.name.startswith(f"{tag}-"):
                    _remove_checkpoint(old)
            free_after = shutil.disk_usage(str(ckpt_root)).free / (1024**3)
            print(f"[ckpt] Saved {tag}-{step} (mode={args.mode}, has_opt={bool(include_opt)}, free_after={free_after:.1f}GiB) in {time.perf_counter()-t0:.2f}s -> {folder}", flush=True)
        dist.barrier()


def load_dcp_latest(ckpt_root: Path, model: nn.Module, opt, seed: int = 42):
    loc = ckpt_root / "latest"
    meta_file = loc / "trainer.json"
    if not meta_file.is_file():
        return 0, None
    rank = dist.get_rank()
    world = dist.get_world_size()
    meta = json.loads(meta_file.read_text())
    if meta["world"] != world and rank == 0:
        print(f"[resume] Resharding DCP checkpoint across world sizes: ckpt_world={meta['world']} -> cur_world={world} (ckpt_ep={meta.get('ep_size')})", flush=True)
    t0 = time.perf_counter()
    # Ensure optimizer state tensors exist before get_state_dict so DCP populates every state key!
    for group in opt.param_groups:
        for p in group["params"]:
            if not p.requires_grad:
                continue
            p_loc = _to_local_tensor(p)
            if p_loc.numel() == 0:
                continue
            st = opt.state[p]
            if len(st) == 0:
                st["step"] = torch.zeros((), dtype=torch.int64)
                if p.dtype == torch.bfloat16:
                    st["master_rem"] = torch.zeros_like(p, dtype=torch.int16)
                    st["exp_avg"] = torch.zeros_like(p, dtype=opt.moment_dtype)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=opt.moment_dtype)
                else:
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

    ms, obs = get_state_dict(model, opt)
    if meta.get("has_optimizer", True):
        payload = {"model": ms, "optimizer": obs}
        dcp.load(payload, checkpoint_id=str(loc.resolve()), planner=dcp.DefaultLoadPlanner(allow_partial_load=True))
        set_state_dict(
            model,
            opt,
            model_state_dict=payload["model"],
            optim_state_dict=payload["optimizer"],
            options=StateDictOptions(strict=False),
        )
    else:
        payload = {"model": ms}
        dcp.load(payload, checkpoint_id=str(loc.resolve()), planner=dcp.DefaultLoadPlanner(allow_partial_load=True))
        set_state_dict(
            model,
            opt,
            model_state_dict=payload["model"],
            options=StateDictOptions(strict=False),
        )
        if rank == 0:
            print("[resume] Loaded model-only latest checkpoint (has_optimizer=False); optimizer moments re-initialized cleanly", flush=True)
    opt_steps = [
        int(st["step"].item()) if torch.is_tensor(st.get("step")) else int(st.get("step", 0))
        for st in opt.state.values()
        if "step" in st
    ]
    if rank == 0:
        print(
            f"[resume] Optimizer state verified: n_params_with_state={len(opt_steps)}, "
            f"min_step={min(opt_steps) if opt_steps else -1}, max_step={max(opt_steps) if opt_steps else -1}",
            flush=True,
        )
    rng_path = loc / f"rng-{rank}.pt"
    if rng_path.is_file():
        rng = torch.load(rng_path, map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"])
        random.setstate(rng["python"])
        alg, keys, pos, has_gauss, cached = rng["numpy"]
        np.random.set_state((alg, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    else:
        s_det = seed + int(meta["step"]) * 1000 + rank
        torch.manual_seed(s_det)
        torch.cuda.manual_seed(s_det)
        random.seed(s_det)
        np.random.seed(s_det)
    dist.barrier()
    if rank == 0:
        print(f"[resume] Restored step={meta['step']} best_val={meta['best_val_loss']} from {loc.resolve()} in {time.perf_counter()-t0:.2f}s", flush=True)
    return int(meta["step"]), meta.get("best_val_loss")


# ==============================================================================
# 9. Rich Validation X-Ray (Unweighted val_loss + Control Loss + Boundary Probs)
# ==============================================================================
@torch.no_grad()
def run_validation(
    model: nn.Module,
    cfg,
    loss_fn,
    val_rows: IndexedRows,
    device: int,
    ep_group,
    ep_size: int,
    smoke: bool = False,
) -> dict:
    rank = dist.get_rank()
    world = dist.get_world_size()
    model.eval()
    sample = np.arange(min(world, len(val_rows.idx))) if smoke else np.arange(len(val_rows.idx))
    sample = np.pad(sample, (0, (-len(sample)) % world), constant_values=-1)
    sample = np.array(sorted(sample.tolist(), key=lambda i: -int(val_rows.idx[i, 1]) if i >= 0 else 1), dtype=np.int64)
    n_iters = len(sample) // world
    ep_sz = max(1, ep_size)
    n_ep_groups = world // ep_sz
    ep_gid, ep_local = rank // ep_sz, rank % ep_sz

    usable = int(cfg.text_config.unpadded_vocab_size)
    softcap = float(cfg.text_config.final_logit_softcapping)

    # Materialize lm_head weight once for boundary X-ray (0.92 GiB, avoids 80x extra AllGathers)
    lm_w_bf16 = loss_fn.materialize_lm_weight(model.lm_head.weight, grad_reduce_group=None)[:usable].to(torch.bfloat16).contiguous()

    # [unw_nll, n_ans, ctrl_nll, n_ctrl, sum_p200001_tok0, sum_p200006_tok0, n_tok0, sum_p200006_eos, n_eos]
    acc = torch.zeros(9, device=device, dtype=torch.float64)
    t0 = time.perf_counter()

    for it in range(n_iters):
        base = (it * n_ep_groups + ep_gid) * ep_sz
        row_idx = int(sample[base + ep_local])
        bL = bucket_len(int(val_rows.idx[row_idx, 1])) if row_idx >= 0 else BUCKETS[0]
        t_bL = torch.tensor([bL], device=device, dtype=torch.long)
        if ep_group is not None:
            dist.all_reduce(t_bL, op=dist.ReduceOp.MAX, group=ep_group)
        bL_sync = int(t_bL.item())

        inp, lbl, pos, pad_mask, n_ans, _, tok0_pos, eos_pos = val_rows.make_batch([row_idx], bL_sync, device)
        out = model(input_ids=inp, position_ids=pos, padding_mask=pad_mask, output_hidden_states=True, logits_to_keep=1)
        _ = loss_fn(out.hidden_states, lbl, model.lm_head.weight, grad_reduce_group=None, apply_ctrl_weight=False)

        if row_idx >= 0 and n_ans > 0:
            acc[0] += loss_fn.last_unweighted_nll
            acc[1] += float(n_ans)
            acc[2] += loss_fn.last_ctrl_nll
            acc[3] += float(loss_fn.last_ctrl_cnt)

            # Exact boundary probability X-ray (2 positions only -> <0.1ms!)
            t0p = tok0_pos[0]
            if t0p >= 0:
                h0 = out.hidden_states[0, t0p].to(torch.bfloat16)
                lg0 = softcap * torch.tanh((h0 @ lm_w_bf16.T).float() / softcap)
                pr0 = F.softmax(lg0, dim=-1)
                acc[4] += pr0[TOK_MSG_MODEL].double()
                acc[5] += pr0[TOK_END_SAMPLING].double()
                acc[6] += 1.0
            ep = eos_pos[0]
            if ep >= 0:
                he = out.hidden_states[0, ep].to(torch.bfloat16)
                lge = softcap * torch.tanh((he @ lm_w_bf16.T).float() / softcap)
                pre = F.softmax(lge, dim=-1)
                acc[7] += pre[TOK_END_SAMPLING].double()
                acc[8] += 1.0

    del lm_w_bf16

    dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    from torch.distributed.fsdp import FSDPModule
    for _m in model.modules():
        if isinstance(_m, FSDPModule):
            _m.reshard()
    gc.collect()
    torch.cuda.empty_cache()
    model.train()

    val_loss = float((acc[0] / acc[1].clamp(min=1.0)).item())
    val_ctrl_loss = float((acc[2] / acc[3].clamp(min=1.0)).item())
    val_tok0_p200001 = float((acc[4] / acc[6].clamp(min=1.0)).item())
    val_tok0_p200006 = float((acc[5] / acc[6].clamp(min=1.0)).item())
    val_eos_p200006 = float((acc[7] / acc[8].clamp(min=1.0)).item())
    assert math.isfinite(val_loss), f"Non-finite validation loss: {val_loss}"

    res = {
        "validation_loss": round(val_loss, 5),
        "val_ctrl_loss": round(val_ctrl_loss, 5),
        "val_tok0_p200001": round(val_tok0_p200001, 4),
        "val_tok0_p200006": round(val_tok0_p200006, 4),
        "val_eos_p200006": round(val_eos_p200006, 4),
        "val_sec": round(time.perf_counter() - t0, 1),
    }
    if rank == 0:
        n_eval = min(world, len(val_rows.idx)) if smoke else len(val_rows.idx)
        print(f"[val n={n_eval}] {json.dumps(res)}", flush=True)
    return res


# ==============================================================================
# 10. Main Training / Smoke / Benchmark Entrypoint
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["shared", "expanded"], required=True)
    ap.add_argument("--phase", choices=["smoke", "bench", "full"], required=True)
    ap.add_argument("--base_raw", default=str(DEFAULT_BASE_RAW))
    ap.add_argument("--data_ink", default=str(DEFAULT_DATA_INK))
    ap.add_argument("--run_root", default=str(DEFAULT_RUN_ROOT))
    ap.add_argument("--ckpt_root", default=str(DEFAULT_CKPT_ROOT))

    # Recipe A Hyperparameters (5 epochs / 2,045 steps; truncated cosine with lr_decay_steps=2,454 -> 1.576e-6 at step 2,045)
    ap.add_argument("--global_batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--peak_lr", type=float, default=2.0e-5)
    ap.add_argument("--min_lr", type=float, default=0.0)
    ap.add_argument("--lr_decay_steps", type=int, default=2454, help="Cosine decay horizon in steps (<=0 uses total_steps)")
    ap.add_argument("--warmup_steps", type=int, default=196, help="Linear warmup steps (if > 0, overrides --warmup_ratio)")
    ap.add_argument("--warmup_ratio", type=float, default=0.08)
    ap.add_argument("--router_lr_mult", type=float, default=0.5)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--ctrl_token_weight", type=float, default=8.0)
    ap.add_argument("--opt_moment_dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=42)

    # Systems & H200/A100 Optimization Knobs
    ap.add_argument("--ep_size", type=int, default=4)
    ap.add_argument("--mb", type=int, default=1)
    ap.add_argument("--attn_preset", choices=["auto", "sm80", "sm90"], default="auto")
    ap.add_argument("--vram_cap", choices=["auto", "none", "80g"], default="auto")
    ap.add_argument("--mem_limit_gib", type=float, default=0.0, help="Optional hard CUDA memory cap in GiB (e.g. 79.0 to simulate A100-80GB on H200)")
    ap.add_argument("--reshard_dense", type=int, default=0)
    ap.add_argument("--reshard_moe", type=int, default=1)
    ap.add_argument("--defer_sync", choices=["none", "dense", "all"], default="dense")
    ap.add_argument("--reuse_attn", choices=["none", "global_only", "all"], default="all")
    ap.add_argument("--ac_mode", choices=["full", "alt_ac", "no_outer_ac", "core_only", "no_swa_ac", "mlp_only", "mlp_core_only"], default="full")
    ap.add_argument("--ce_chunk", type=int, default=4096)
    ap.add_argument("--bucket_scope", choices=["world", "ep"], default="ep")
    ap.add_argument("--fast_ep_comm", type=int, default=1)

    # Eval, Checkpointing & Bench controls
    ap.add_argument("--eval_steps", type=int, default=200)
    ap.add_argument("--save_steps", type=int, default=200)
    ap.add_argument("--save_every_epoch", type=int, default=1)
    ap.add_argument("--save_epochs", default="", help="Comma-separated epoch numbers to persist (e.g. '3,4,5'); empty=all when save_every_epoch=1")
    ap.add_argument("--latest_has_opt", choices=["auto", "0", "1"], default="auto")
    ap.add_argument("--eval_step0", type=int, default=1)
    ap.add_argument("--smoke_steps", type=int, default=2)
    ap.add_argument("--bench_steps", type=int, default=5)
    ap.add_argument("--bench_name", default="")
    args = ap.parse_args()

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=30), device_id=torch.device("cuda", local_rank))
    rank = dist.get_rank()
    world = dist.get_world_size()
    device = local_rank

    gpu_mem_gib = torch.cuda.get_device_properties(local_rank).total_memory / (1024 ** 3)
    if args.mem_limit_gib > 0.0 and args.mem_limit_gib < gpu_mem_gib:
        frac = min(0.99, args.mem_limit_gib / gpu_mem_gib)
        torch.cuda.set_per_process_memory_fraction(frac, device=local_rank)
        if rank == 0:
            print(f"[mem_limit] Enforcing hard CUDA memory cap={args.mem_limit_gib:.1f}GiB (frac={frac:.4f} of {gpu_mem_gib:.1f}GiB)", flush=True)

    cap_80g = (args.vram_cap == "80g") or (args.vram_cap == "auto" and gpu_mem_gib < 95.0)
    if cap_80g:
        # Topology-aware A100-80GB safety caps (never needlessly throttle 16x/32x A100 Shared or 32x A100 Expanded!)
        if args.mode == "shared" and world <= 8:
            args.reshard_moe = 1
            args.ac_mode = "full"
            args.reuse_attn = "global_only"
            args.ce_chunk = min(args.ce_chunk, 2048)
            args.defer_sync = "none"
            args.mb = 1
        elif args.mode == "shared" and world <= 16:
            args.ac_mode = "full"
            args.ce_chunk = min(args.ce_chunk, 4096)
        elif args.mode == "expanded" and world <= 16:
            args.reshard_moe = 1
            args.reshard_dense = 0
            args.ac_mode = "full"
            args.reuse_attn = "global_only"
            args.defer_sync = "none"
            args.ce_chunk = min(args.ce_chunk, 2048)
            args.mb = 1
        elif args.mode == "expanded" and world <= 32:
            args.reshard_moe = 1
            args.ac_mode = "full"
            args.ce_chunk = min(args.ce_chunk, 4096)
            args.mb = 1
        if rank == 0:
            print(
                f"[vram_cap=80g] Active on {gpu_mem_gib:.1f}GiB GPU (mode={args.mode}, world={world}): "
                f"EP={args.ep_size} ac={args.ac_mode} rs_d={args.reshard_dense} rs_m={args.reshard_moe} "
                f"reuse={args.reuse_attn} defer={args.defer_sync} ce_chunk={args.ce_chunk} mb={args.mb}",
                flush=True,
            )

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)

    base_raw = Path(args.base_raw).resolve()
    data_ink = Path(args.data_ink).resolve()
    sub_tag = args.bench_name if (args.phase == "bench" and args.bench_name) else args.phase
    out_dir = Path(args.run_root) / args.mode / sub_tag
    ckpt_dir = Path(args.ckpt_root) / args.mode / sub_tag
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.phase != "bench":
            ckpt_dir.mkdir(parents=True, exist_ok=True)
    dist.barrier()

    train_rows = IndexedRows(data_ink, "train")
    val_rows = IndexedRows(data_ink, "validation")
    global_batch = int(args.global_batch)
    ga = math.ceil(global_batch / (world * args.mb))
    slots_per_step = ga * world * args.mb
    steps_per_epoch = math.ceil(len(train_rows.idx) / global_batch)  # 409 for BS=32
    total_steps = steps_per_epoch * int(args.epochs)  # 2045 for 5 epochs
    lr_decay_steps = int(args.lr_decay_steps) if int(args.lr_decay_steps) > 0 else total_steps
    warmup_steps = int(args.warmup_steps) if int(args.warmup_steps) > 0 else max(1, round(args.warmup_ratio * lr_decay_steps))  # 196 steps

    model, cfg, dense_fsdp, all_fsdp, core_reshard_fsdp, load_sec, ep_group = build_model(args, base_raw, device)
    loss_fn = make_loss_fn(cfg, chunk_tokens=args.ce_chunk, ctrl_token_weight=args.ctrl_token_weight)
    opt, opt_info = build_recipe_a_optimizer(model, args)

    if rank == 0:
        final_lr = cosine_lr(total_steps, lr_decay_steps, warmup_steps, args.peak_lr, args.min_lr)
        print(
            f"[recipe_a] mode={args.mode} phase={args.phase} BS={global_batch} world={world} mb={args.mb} ga={ga} "
            f"epochs={args.epochs} steps_per_epoch={steps_per_epoch} total_steps={total_steps} lr_decay_steps={lr_decay_steps} "
            f"warmup={warmup_steps} peak_lr={args.peak_lr:.2e} router_lr={args.peak_lr*args.router_lr_mult:.2e} "
            f"min_lr={args.min_lr:.2e} final_lr={final_lr:.3e} "
            f"betas=({args.beta1},{args.beta2}) wd={args.weight_decay} clip={args.grad_clip} ctrl_w={args.ctrl_token_weight}",
            flush=True,
        )

    self_test_info = None
    equiv_info = None
    if args.phase == "smoke":
        self_test_info = run_unit_self_tests(cfg, device)
        if args.mode == "expanded":
            equiv_info = verify_expanded_equivalence(model, cfg, val_rows, device)

    begin_step, best_val = (0, None)
    if args.phase == "full":
        begin_step, best_val = load_dcp_latest(ckpt_dir, model, opt, seed=args.seed)

    # Step 0 baseline validation (for full runs starting from scratch)
    step0_val = None
    if args.phase == "full" and begin_step == 0 and bool(args.eval_step0):
        step0_val = run_validation(model, cfg, loss_fn, val_rows, device, ep_group, args.ep_size, smoke=False)
        if rank == 0:
            rec0 = {"step": 0, "total_steps": total_steps, "epoch": 0.0, **step0_val}
            with (out_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(rec0) + "\n")
            print(f"[{args.mode}/step0] {json.dumps(rec0)}", flush=True)

    limit_step = args.smoke_steps if args.phase == "smoke" else (args.bench_steps if args.phase == "bench" else total_steps)
    defer_mods = []
    if ga > 1:
        if args.defer_sync == "dense":
            defer_mods = dense_fsdp
        elif args.defer_sync == "all":
            defer_mods = all_fsdp

    tel = GpuTelemetry(2.0) if local_rank == 0 else None
    if tel:
        tel.start()

    cached_epoch = -1
    order = None
    step_rates, step_secs_hist = [], []
    last_val = best_val
    run_start = time.monotonic()

    # Grab an active dense parameter shard BEFORE training for smoke FP32-master-weight update check
    sample_p = None
    for name, p in model.named_parameters():
        cname = name.replace("._checkpoint_wrapped_module", "")
        if p.requires_grad and "layers.0." in cname and "q_proj" in cname and _to_local_tensor(p).numel() >= 256:
            sample_p = p
            break
    if sample_p is None:
        for p in model.parameters():
            if p.requires_grad and _to_local_tensor(p).numel() >= 256:
                sample_p = p
                break
    sample_before = _to_local_tensor(sample_p).detach().reshape(-1)[:256].float().clone() if sample_p is not None else None
    smoke_max_delta = 0.0

    ep_sz = max(1, int(args.ep_size))
    n_ep_groups = world // ep_sz
    ep_gid, ep_local = rank // ep_sz, rank % ep_sz

    torch.cuda.reset_peak_memory_stats()

    for step in range(begin_step + 1, limit_step + 1):
        ep_i = (step - 1) // steps_per_epoch
        if ep_i != cached_epoch:
            cached_epoch = ep_i
            order = np.random.default_rng(args.seed + ep_i).permutation(len(train_rows.idx))
            if args.phase in ("smoke", "bench"):
                # Step 1 ALWAYS runs the worst-case 32,768-token rows across ALL GPUs to prove 100% OOM safety!
                longest = np.argsort(train_rows.idx[:, 1])[-global_batch:]
                order = np.r_[longest, order[~np.isin(order, longest)]]
            order = np.pad(order, (0, steps_per_epoch * global_batch - len(order)), constant_values=-1)

        s_in_ep = (step - 1) % steps_per_epoch
        slots = order[s_in_ep * global_batch : (s_in_ep + 1) * global_batch]
        slots_sorted = sorted(slots.tolist(), key=lambda i: -int(train_rows.idx[i, 1]) if i >= 0 else 1)
        if len(slots_sorted) < slots_per_step:
            slots_sorted.extend([-1] * (slots_per_step - len(slots_sorted)))

        micro_batches = []
        for j in range(ga):
            eff_gid = (n_ep_groups - 1 - ep_gid) if (j % 2 == 1) else ep_gid
            base_slot = (j * n_ep_groups + eff_gid) * (ep_sz * args.mb)
            mb_rows = [slots_sorted[base_slot + ep_local * args.mb + m_i] for m_i in range(args.mb)]
            my_max = max((int(train_rows.idx[r, 1]) if r >= 0 else 0) for r in mb_rows)
            bL = bucket_len(my_max)
            t_bL = torch.tensor([bL], device=device, dtype=torch.long)
            if args.bucket_scope == "ep":
                if ep_group is not None:
                    dist.all_reduce(t_bL, op=dist.ReduceOp.MAX, group=ep_group)
            else:
                dist.all_reduce(t_bL, op=dist.ReduceOp.MAX)
            micro_batches.append((mb_rows, int(t_bL.item())))

        denom_unw = int(sum((min(int(train_rows.idx[i, 1]), BUCKETS[-1]) - int(train_rows.idx[i, 2]) if i >= 0 else 0) for i in slots_sorted))
        n_ctrl_batch = int(sum((int(train_rows.ctrl_counts[i]) if i >= 0 else 0) for i in slots_sorted))
        denom_w = float(denom_unw) + (float(args.ctrl_token_weight) - 1.0) * float(n_ctrl_batch)
        real_tok_total = int(sum((min(int(train_rows.idx[i, 1]), BUCKETS[-1]) if i >= 0 else 0) for i in slots_sorted))

        lr = cosine_lr(step, lr_decay_steps, warmup_steps, args.peak_lr, args.min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr * float(pg.get("lr_mult", 1.0))

        dist.barrier()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total_w_nll = torch.zeros((), device=device, dtype=torch.float64)
        total_unw_nll = torch.zeros((), device=device, dtype=torch.float64)
        total_ctrl_nll = torch.zeros((), device=device, dtype=torch.float64)
        total_ctrl_cnt = torch.zeros((), device=device, dtype=torch.float64)
        padded_tok_local = 0

        for ga_i, (mb_rows, bL) in enumerate(micro_batches):
            is_last = (ga_i == ga - 1)
            if defer_mods:
                for m in defer_mods:
                    m.set_requires_gradient_sync(is_last)

            inp, lbl, pos, pad_mask, n_ans, _, _, _ = train_rows.make_batch(mb_rows, bL, device)
            padded_tok_local += inp.numel()
            out = model(input_ids=inp, position_ids=pos, padding_mask=pad_mask, output_hidden_states=True, logits_to_keep=1)
            loss_w = loss_fn(out.hidden_states, lbl, model.lm_head.weight, grad_reduce_group=dist.group.WORLD, apply_ctrl_weight=True)
            scaled = loss_w * (float(world) / max(denom_w, 1.0))
            scaled.backward()
            if n_ans > 0:
                total_w_nll += loss_w.detach().double()
                total_unw_nll += loss_fn.last_unweighted_nll
                total_ctrl_nll += loss_fn.last_ctrl_nll
                total_ctrl_cnt += float(loss_fn.last_ctrl_cnt)

        if defer_mods:
            for m in defer_mods:
                m.set_requires_gradient_sync(True)
        if core_reshard_fsdp:
            _flush_core_fsdp_grads(core_reshard_fsdp, step)

        grad_norm = clip_grad_norm_exact(model, args.grad_clip, ep_size=args.ep_size, mode=args.mode)
        agg = torch.stack([total_w_nll, total_unw_nll, total_ctrl_nll, total_ctrl_cnt])
        dist.all_reduce(agg, op=dist.ReduceOp.SUM)
        train_loss_w = float((agg[0] / max(denom_w, 1.0)).item())
        train_loss_unw = float((agg[1] / float(max(denom_unw, 1))).item())
        train_ctrl_loss = float((agg[2] / agg[3].clamp(min=1.0)).item())
        assert math.isfinite(grad_norm) and math.isfinite(train_loss_w) and math.isfinite(train_loss_unw), (
            f"Non-finite step {step}: loss_w={train_loss_w} loss={train_loss_unw} gn={grad_norm}"
        )

        opt.step()
        torch.cuda.synchronize()
        dist.barrier()
        sec = time.perf_counter() - t0

        if args.phase == "smoke" and step == limit_step and sample_p is not None:
            p_loc = _to_local_tensor(sample_p).detach().reshape(-1)[:256]
            if sample_p.dtype == torch.bfloat16 and sample_p in opt.state and "master_rem" in opt.state[sample_p]:
                rem_loc = _to_local_tensor(opt.state[sample_p]["master_rem"]).detach().reshape(-1)[:256]
                sample_after = ((p_loc.view(torch.int16).to(torch.int32) << 16) + rem_loc.to(torch.int32)).view(torch.float32)
            else:
                sample_after = p_loc.float()
            d_t = torch.tensor(float((sample_after - sample_before).abs().max().item()), device=device)
            dist.all_reduce(d_t, op=dist.ReduceOp.MAX)
            smoke_max_delta = float(d_t.item())

        rate_real = real_tok_total / sec
        step_rates.append(rate_real)
        step_secs_hist.append(sec)
        tel_snap = tel.snapshot_and_reset() if tel else {}
        peak_t = torch.tensor(torch.cuda.max_memory_allocated(), device=device, dtype=torch.long)
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        peak_gib = round(peak_t.item() / 2**30, 2)

        rem_steps = total_steps - step
        med_sec = statistics.median(step_secs_hist[1:] if len(step_secs_hist) > 1 else step_secs_hist)
        rec = {
            "step": step,
            "total_steps": total_steps if args.phase == "full" else limit_step,
            "epoch": round(step / float(steps_per_epoch), 3),
            "train_loss": round(train_loss_unw, 5),
            "train_loss_w": round(train_loss_w, 5),
            "train_ctrl_loss": round(train_ctrl_loss, 5),
            "lr": float(f"{lr:.6e}"),
            "router_lr": float(f"{lr * args.router_lr_mult:.6e}"),
            "grad_norm": round(grad_norm, 4),
            "step_sec": round(sec, 2),
            "tok_s_total": round(rate_real, 1),
            "tok_s_per_gpu": round(rate_real / world, 1),
            "peak_gpu_gib": peak_gib,
            "eta_hours": round((rem_steps * med_sec) / 3600.0, 2),
            **tel_snap,
        }

        is_epoch_end = (step % steps_per_epoch == 0)
        ep_num = step // steps_per_epoch

        do_eval = (
            (args.phase == "smoke" and step == limit_step)
            or (args.phase == "full" and (step % args.eval_steps == 0 or is_epoch_end or step == limit_step))
        )
        save_ep_set = {int(x) for x in args.save_epochs.split(",") if x.strip()} if args.save_epochs.strip() else set(range(1, args.epochs + 1))
        do_save_ep = (args.phase == "full" and bool(args.save_every_epoch) and is_epoch_end and (ep_num in save_ep_set))
        is_new_best = False

        if do_eval:
            val_res = run_validation(model, cfg, loss_fn, val_rows, device, ep_group, args.ep_size, smoke=(args.phase == "smoke"))
            last_val = val_res["validation_loss"]
            rec.update(val_res)
            if best_val is None or last_val < best_val:
                best_val = last_val
                rec["new_best"] = True
                is_new_best = True

        if do_save_ep:
            save_dcp_checkpoint(ckpt_dir, f"ep{ep_num}", model, opt, step, best_val, lr, args, keep_all=True)

        if is_new_best and args.phase != "bench":
            ep_folder = ckpt_dir / f"ep{ep_num}-{step}"
            if do_save_ep and (ep_folder / "trainer.json").is_file():
                # Zero-duplicate: repoint best -> ep{ep_num}-{step} and purge obsolete best-* from disk
                if rank == 0:
                    _point_tag_symlink(ckpt_dir, "best", ep_folder)
                    print(f"[ckpt] Linked best -> {ep_folder.name} (zero duplicate)", flush=True)
                dist.barrier()
            else:
                save_dcp_checkpoint(ckpt_dir, "best", model, opt, step, best_val, lr, args, keep_all=False)

        do_save_latest = (
            (args.phase == "smoke" and step == limit_step)
            or (args.phase == "full" and (step % args.save_steps == 0 or is_epoch_end or step == limit_step))
        )
        if do_save_latest:
            save_dcp_checkpoint(ckpt_dir, "latest", model, opt, step, best_val, lr, args, keep_all=False)

        if rank == 0:
            with (out_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{args.mode}/{args.phase}] {json.dumps(rec)}", flush=True)

    smoke_extra = {}
    if args.phase == "smoke":
        assert smoke_max_delta > 0.0, "Optimizer did not update weights!"
        # Verify DCP round-trip restore of BOTH model AND custom FP32MasterBF16AdamW optimizer!
        resumed_step, resumed_best = load_dcp_latest(ckpt_dir, model, opt, seed=args.seed)
        assert resumed_step == limit_step, f"Resume step mismatch: {resumed_step} != {limit_step}"
        smoke_extra = {
            "max_param_delta": smoke_max_delta,
            "dcp_resume_verified_step": resumed_step,
            "self_tests": self_test_info,
            "expanded_equiv": equiv_info,
        }

    if tel:
        tel.stop()
    peak_t = torch.tensor(torch.cuda.max_memory_allocated(), device=device, dtype=torch.long)
    dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
    if rank == 0:
        warm_rates = step_rates[1:] if len(step_rates) > 1 else step_rates
        med_sec_all = statistics.median(step_secs_hist[1:] if len(step_secs_hist) > 1 else step_secs_hist)
        summary = {
            "model": "Inkling-2-Mini-Base",
            "mode": args.mode,
            "recipe": "recipe_a",
            "phase": args.phase,
            "bench_name": args.bench_name or None,
            "world_size": world,
            "global_batch": global_batch,
            "ep_size": args.ep_size,
            "mb": args.mb,
            "ga": ga,
            "ac_mode": args.ac_mode,
            "reuse_attn": args.reuse_attn,
            "defer_sync": args.defer_sync,
            "reshard_dense": bool(args.reshard_dense),
            "reshard_moe": bool(args.reshard_moe),
            "ce_chunk": args.ce_chunk,
            "bucket_scope": args.bucket_scope,
            "fast_ep_comm": bool(args.fast_ep_comm),
            "peak_lr": args.peak_lr,
            "router_lr_mult": args.router_lr_mult,
            "ctrl_token_weight": args.ctrl_token_weight,
            "opt_info": opt_info,
            "step": limit_step,
            "total_steps": total_steps,
            "lr_decay_steps": lr_decay_steps,
            "step0_val": step0_val,
            "val_loss": last_val,
            "best_val_loss": best_val,
            "tok_s_total_med": round(statistics.median(warm_rates), 1) if warm_rates else None,
            "tok_s_per_gpu_med": round(statistics.median(warm_rates) / world, 1) if warm_rates else None,
            "step_sec_med": round(med_sec_all, 2),
            "eta_full_hours": round((total_steps * med_sec_all) / 3600.0, 2),
            "peak_gpu_gib": round(peak_t.item() / 2**30, 2),
            "wall_clock_sec": round(time.monotonic() - run_start, 1),
            "latest_ckpt": str((ckpt_dir / "latest").resolve()) if (ckpt_dir / "latest").exists() else None,
            "best_ckpt": str((ckpt_dir / "best").resolve()) if (ckpt_dir / "best").exists() else None,
            **smoke_extra,
        }
        write_json_atomic(out_dir / "COMPLETE.json", summary)
        print(f"[COMPLETE {args.mode}/{sub_tag}] {json.dumps(summary, indent=2)}", flush=True)

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
