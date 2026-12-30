"""Production Continuous-Batching Paged-KV + FlashAttention-2 + Triton Sparse-GQA + Triton CausalConv1d + CUDA Graph engine for GLM5.4.

Supports:
  - Qwen3-4B-Base/{glm54, glm54_growth}   (default max_batch=24, use_cudagraph=True)
  - Qwen3.5-2B-Base/{glm54, glm54_growth} (default max_batch=64, use_cudagraph=False)

Key guarantees:
  1. Exact 801 evaluation protocol: temperature=1.0, top_p=0.7, top_k=disabled, bfloat16,
     seed = 42 + 100*q + repeat (per-request CUDA Generator), atomic q{q:04}-r{repeat:02}.json writes.
  2. Dynamic slot-refill (continuous batching): finished short requests immediately flush to disk,
     release their paged KV blocks, and prefill the next pending request without waiting for stragglers.
  3. Zero-OOM KV backpressure + safe preemption: pauses admission when free blocks fall below watermark,
     and if active streams still exhaust blocks, preempts the shortest active request back to pending queue.
  4. Startup parity verification against unmodified HF AutoModelForCausalLM before freeing unfused weights.
"""
from collections import deque
from copy import copy
import gc
from importlib import import_module
import math
from pathlib import Path
import time
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from flash_attn import flash_attn_with_kvcache

BLOCK_SIZE = 256
BLOCK_SHIFT = 8
BLOCK_MASK = 255


@triton.jit
def _causal_conv1d_update_d4_silu_kernel(
    X_ptr,       # [B, D]
    STATE_ptr,   # [B, D, 4] (updated in-place)
    W_ptr,       # [D, 4]
    B_ptr,       # [D] or dummy
    OUT_ptr,     # [B, D]
    stride_xb, stride_xd,
    stride_sb, stride_sd, stride_sk,
    stride_wd, stride_wk,
    stride_ob, stride_od,
    D: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    b = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D

    s_base = STATE_ptr + b * stride_sb + offs_d * stride_sd
    s1 = tl.load(s_base + 1 * stride_sk, mask=mask, other=0.0)
    s2 = tl.load(s_base + 2 * stride_sk, mask=mask, other=0.0)
    s3 = tl.load(s_base + 3 * stride_sk, mask=mask, other=0.0)
    x0 = tl.load(X_ptr + b * stride_xb + offs_d * stride_xd, mask=mask, other=0.0)

    tl.store(s_base + 0 * stride_sk, s1, mask=mask)
    tl.store(s_base + 1 * stride_sk, s2, mask=mask)
    tl.store(s_base + 2 * stride_sk, s3, mask=mask)
    tl.store(s_base + 3 * stride_sk, x0, mask=mask)

    w_base = W_ptr + offs_d * stride_wd
    w0 = tl.load(w_base + 0 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_wk, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_wk, mask=mask, other=0.0).to(tl.float32)

    acc = s1.to(tl.float32) * w0 + s2.to(tl.float32) * w1 + s3.to(tl.float32) * w2 + x0.to(tl.float32) * w3
    if HAS_BIAS:
        acc += tl.load(B_ptr + offs_d, mask=mask, other=0.0).to(tl.float32)
    out = acc * tl.sigmoid(acc)
    tl.store(OUT_ptr + b * stride_ob + offs_d * stride_od, out.to(OUT_ptr.dtype.element_ty), mask=mask)


def triton_causal_conv1d_update(hidden_states, conv_state, weight, bias=None, activation=None):
    if hidden_states.shape[-1] == 1 and conv_state.shape[-1] == 4 and activation in ("silu", "swish"):
        x2 = hidden_states.squeeze(-1).contiguous()
        B, D = x2.shape
        out = torch.empty_like(x2)
        has_bias = bias is not None
        b_ptr = bias if has_bias else weight
        BLOCK_D = 128
        grid = (B, triton.cdiv(D, BLOCK_D))
        _causal_conv1d_update_d4_silu_kernel[grid](
            x2, conv_state, weight, b_ptr, out,
            x2.stride(0), x2.stride(1),
            conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
            weight.stride(0), weight.stride(1),
            out.stride(0), out.stride(1),
            D=D, HAS_BIAS=has_bias, BLOCK_D=BLOCK_D,
        )
        return out.unsqueeze(-1)
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_causal_conv1d_update
    return torch_causal_conv1d_update(hidden_states, conv_state, weight, bias=bias, activation=activation)


@triton.jit
def _paged_pooled_scores_kernel(
    QM_ptr,       # [B, D] float32
    PK_ptr,       # [NUM_BLOCKS, 256, D] float32
    BT_ptr,       # [B, MAX_BLOCKS] int32
    SEQLENS_ptr,  # [B] int32 (cur_len >= 1)
    SCORES_ptr,   # [B, CAP_TOKENS] float32
    stride_qmb, stride_qmd,
    stride_pkb, stride_pks, stride_pkd,
    stride_btb, stride_btk,
    stride_sb, stride_ss,
    HEAD_DIM: tl.constexpr,
    CHUNK: tl.constexpr,
):
    b = tl.program_id(0)
    blk_idx = tl.program_id(1)
    sub = tl.program_id(2)
    cur_len = tl.load(SEQLENS_ptr + b)
    tok_start = blk_idx * 256 + sub * CHUNK
    offs_t = tl.arange(0, CHUNK)
    tok_pos = tok_start + offs_t
    valid = tok_pos < cur_len

    if tok_start >= cur_len:
        tl.store(SCORES_ptr + b * stride_sb + tok_pos * stride_ss, -float("inf"))
        return

    phys_blk = tl.load(BT_ptr + b * stride_btb + blk_idx * stride_btk)
    offs_d = tl.arange(0, HEAD_DIM)
    qm = tl.load(QM_ptr + b * stride_qmb + offs_d * stride_qmd)
    pk_ptrs = PK_ptr + phys_blk * stride_pkb + (sub * CHUNK + offs_t)[:, None] * stride_pks + offs_d[None, :] * stride_pkd
    pk = tl.load(pk_ptrs, mask=valid[:, None], other=0.0)
    sc = tl.sum(pk * qm[None, :], axis=1)
    sc = tl.where(valid, sc, -float("inf"))
    tl.store(SCORES_ptr + b * stride_sb + tok_pos * stride_ss, sc)


def paged_pooled_scores(q_mean_f32, pooled_k_paged, block_table, cur_lens, cap_blocks: int, scores_buf: torch.Tensor):
    B, D = q_mean_f32.shape
    CHUNK = 32
    grid = (B, cap_blocks, 256 // CHUNK)
    _paged_pooled_scores_kernel[grid](
        q_mean_f32, pooled_k_paged, block_table, cur_lens, scores_buf,
        q_mean_f32.stride(0), q_mean_f32.stride(1),
        pooled_k_paged.stride(0), pooled_k_paged.stride(1), pooled_k_paged.stride(2),
        block_table.stride(0), block_table.stride(1),
        scores_buf.stride(0), scores_buf.stride(1),
        HEAD_DIM=D, CHUNK=CHUNK,
    )
    return scores_buf[:, : cap_blocks * 256]


@triton.jit
def _paged_sparse_gqa_decode_kernel(
    Q_ptr,            # [B, H_q, D]
    GK_ptr,           # [NUM_BLOCKS, 256, H_kv, D]
    GV_ptr,           # [NUM_BLOCKS, 256, H_kv, D]
    BT_ptr,           # [B, MAX_BLOCKS] int32
    IDX_ptr,          # [B, TOPK] int64
    LK_ptr,           # [B, WIN, H_kv, D]
    LV_ptr,           # [B, WIN, H_kv, D]
    SEQLENS_ptr,      # [B] int32 (cur_len >= 1)
    OUT_ptr,          # [B, H_q, D]
    stride_qb, stride_qh, stride_qd,
    stride_gkb, stride_gks, stride_gkh, stride_gkd,
    stride_btb, stride_btk,
    stride_idxb, stride_idxs,
    stride_lkb, stride_lks, stride_lkh, stride_lkd,
    stride_ob, stride_oh, stride_od,
    scale,
    TOPK: tl.constexpr,
    WIN: tl.constexpr,
    GQA: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_LOCAL: tl.constexpr,
):
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    cur_len = tl.load(SEQLENS_ptr + b)
    n_global = tl.minimum(cur_len, TOPK)

    offs_g = tl.arange(0, GQA)
    offs_d = tl.arange(0, HEAD_DIM)
    q_heads = kv_h * GQA + offs_g

    q_ptrs = Q_ptr + b * stride_qb + q_heads[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q = tl.load(q_ptrs).to(tl.float32) * scale

    m_i = tl.full((GQA,), -float("inf"), tl.float32)
    l_i = tl.zeros((GQA,), tl.float32)
    acc = tl.zeros((GQA, HEAD_DIM), tl.float32)

    bt_base = BT_ptr + b * stride_btb
    idx_base = IDX_ptr + b * stride_idxb

    for s in range(0, TOPK):
        if s < n_global:
            pos = tl.load(idx_base + s * stride_idxs)
            blk_idx = pos >> 8
            off = pos & 255
            phys_blk = tl.load(bt_base + blk_idx * stride_btk)
            k = tl.load(GK_ptr + phys_blk * stride_gkb + off * stride_gks + kv_h * stride_gkh + offs_d * stride_gkd).to(tl.float32)
            v = tl.load(GV_ptr + phys_blk * stride_gkb + off * stride_gks + kv_h * stride_gkh + offs_d * stride_gkd).to(tl.float32)
            score = tl.sum(q * k[None, :], axis=1)
            m_new = tl.maximum(m_i, score)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(score - m_new)
            acc = acc * alpha[:, None] + p[:, None] * v[None, :]
            l_i = l_i * alpha + p
            m_i = m_new

    if HAS_LOCAL:
        n_local = tl.minimum(cur_len, WIN)
        lk_base = LK_ptr + b * stride_lkb + kv_h * stride_lkh
        lv_base = LV_ptr + b * stride_lkb + kv_h * stride_lkh
        last_pos = cur_len - 1
        for w in range(0, WIN):
            if w < n_local:
                ring_slot = (last_pos - w) % WIN
                k = tl.load(lk_base + ring_slot * stride_lks + offs_d * stride_lkd).to(tl.float32)
                v = tl.load(lv_base + ring_slot * stride_lks + offs_d * stride_lkd).to(tl.float32)
                score = tl.sum(q * k[None, :], axis=1)
                m_new = tl.maximum(m_i, score)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(score - m_new)
                acc = acc * alpha[:, None] + p[:, None] * v[None, :]
                l_i = l_i * alpha + p
                m_i = m_new

    out = (acc / l_i[:, None]).to(OUT_ptr.dtype.element_ty)
    out_ptrs = OUT_ptr + b * stride_ob + q_heads[:, None] * stride_oh + offs_d[None, :] * stride_od
    tl.store(out_ptrs, out)


def paged_sparse_gqa_decode(q, gk_paged, gv_paged, block_table, idx, seqlens, lk=None, lv=None, topk=64, win=128):
    q2 = q.squeeze(1)
    B, H_q, D = q2.shape
    H_kv = gk_paged.shape[2]
    gqa = H_q // H_kv
    out = torch.empty_like(q2)
    has_local = lk is not None
    dummy = gk_paged if not has_local else lk
    dummy_v = gv_paged if not has_local else lv
    _paged_sparse_gqa_decode_kernel[(B, H_kv)](
        q2, gk_paged, gv_paged, block_table, idx, dummy, dummy_v, seqlens, out,
        q2.stride(0), q2.stride(1), q2.stride(2),
        gk_paged.stride(0), gk_paged.stride(1), gk_paged.stride(2), gk_paged.stride(3),
        block_table.stride(0), block_table.stride(1),
        idx.stride(0), idx.stride(1),
        dummy.stride(0), dummy.stride(1), dummy.stride(2), dummy.stride(3),
        out.stride(0), out.stride(1), out.stride(2),
        1.0 / math.sqrt(D),
        TOPK=topk, WIN=win, GQA=gqa, HEAD_DIM=D, HAS_LOCAL=has_local,
    )
    return out.unsqueeze(1)


def _rms_norm(x, weight, eps, plus_one=False):
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    w = (1.0 + weight.float()) if plus_one else weight.float()
    return (xf * inv * w).to(x.dtype)


def _apply_rope_single(q, k, cos, sin, partial_dim=None):
    if partial_dim is None or partial_dim == q.shape[-1]:
        d2 = q.shape[-1] // 2
        q1, q2 = q[..., :d2], q[..., d2:]
        k1, k2 = k[..., :d2], k[..., d2:]
        qr = torch.cat((q1 * cos[..., :d2] - q2 * sin[..., :d2], q2 * cos[..., d2:] + q1 * sin[..., d2:]), dim=-1)
        kr = torch.cat((k1 * cos[..., :d2] - k2 * sin[..., :d2], k2 * cos[..., d2:] + k1 * sin[..., d2:]), dim=-1)
        return qr, kr
    p = partial_dim
    d2 = p // 2
    q_rot_in, k_rot_in = q[..., :p], k[..., :p]
    q1, q2 = q_rot_in[..., :d2], q_rot_in[..., d2:]
    k1, k2 = k_rot_in[..., :d2], k_rot_in[..., d2:]
    q_rot = torch.cat((q1 * cos[..., :d2] - q2 * sin[..., :d2], q2 * cos[..., d2:] + q1 * sin[..., d2:]), dim=-1)
    k_rot = torch.cat((k1 * cos[..., :d2] - k2 * sin[..., :d2], k2 * cos[..., d2:] + k1 * sin[..., d2:]), dim=-1)
    return torch.cat((q_rot, q[..., p:]), dim=-1), torch.cat((k_rot, k[..., p:]), dim=-1)


class GLM54PagedEngine:
    """Continuous-batching Paged-KV + FA2 + Triton Sparse GQA + Triton CausalConv1d + CUDA Graph engine."""

    def __init__(
        self,
        hf_model,
        max_batch: int,
        max_seq: int = 33792,
        use_cudagraph: bool = True,
        free_unfused: bool = True,
        num_blocks: int | None = None,
        kv_mem_frac: float = 0.82,
    ):
        self.model = hf_model
        self.cfg = hf_model.config
        self.device = next(hf_model.parameters()).device
        self.dtype = next(hf_model.parameters()).dtype
        self.max_batch = max_batch
        self.max_seq = ((max_seq + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
        self.max_blocks_per_seq = self.max_seq // BLOCK_SIZE
        self.use_cudagraph = use_cudagraph
        self.hybrid = "linear_attention" in (getattr(self.cfg, "layer_types", None) or ())
        self.rms_plus_one = self.hybrid
        self.eps = float(self.cfg.rms_norm_eps)
        self.gate_eps = float(self.cfg.gate_norm_eps)
        self.topk = int(self.cfg.global_topk)
        self.win = int(self.cfg.local_window)
        self.loop_start = int(self.cfg.loop_start)
        self.loop_end = int(self.cfg.loop_end)
        self.width = self.loop_end - self.loop_start
        self.indep = bool(self.cfg.independent_core)
        self.n_layers = int(self.cfg.num_hidden_layers)
        self.coda_start = self.loop_end + self.width if self.indep else self.loop_end
        self.n_heads = int(self.cfg.num_attention_heads)
        self.n_kv = int(self.cfg.num_key_value_heads)
        self.head_dim = int(self.cfg.head_dim)
        self.glm_mod = import_module("GLM5-4.modeling_loop")

        self.fused_qkv = {}
        self.fused_gate_up = {}
        self.q_dim = {}
        self.kv_dim = {}
        self.o_in = {}
        self.layer_is_linear = []
        self.has_output_gate = False
        for i, layer in enumerate(hf_model.model.layers):
            is_lin = getattr(layer, "layer_type", None) == "linear_attention"
            self.layer_is_linear.append(is_lin)
            self.fused_gate_up[i] = torch.cat(
                [layer.mlp.gate_proj.weight.data, layer.mlp.up_proj.weight.data], dim=0
            ).contiguous()
            if free_unfused:
                layer.mlp.gate_proj = None
                layer.mlp.up_proj = None
            if is_lin:
                layer.linear_attn.causal_conv1d_update = triton_causal_conv1d_update
            else:
                attn = layer.self_attn
                qd = attn.q_proj.weight.shape[0]
                kvd = attn.k_proj.weight.shape[0]
                self.q_dim[i] = qd
                self.kv_dim[i] = kvd
                self.o_in[i] = attn.o_proj.in_features
                if qd == 2 * attn.o_proj.in_features:
                    self.has_output_gate = True
                self.fused_qkv[i] = torch.cat(
                    [attn.q_proj.weight.data, attn.k_proj.weight.data, attn.v_proj.weight.data], dim=0
                ).contiguous()
                if free_unfused:
                    attn.q_proj = None
                    attn.k_proj = None
                    attn.v_proj = None

        gc.collect()
        torch.cuda.empty_cache()

        # Precompute RoPE table
        dummy = torch.empty((1, self.max_seq, self.cfg.hidden_size), device=self.device, dtype=self.dtype)
        pos_1d = torch.arange(self.max_seq, device=self.device).unsqueeze(0)
        pos_in = pos_1d[None].expand(3, -1, -1) if self.hybrid else pos_1d
        cos, sin = hf_model.model.rotary_emb(dummy, pos_in)
        self.cos_table = cos[0].contiguous()
        self.sin_table = sin[0].contiguous()
        self.rot_dim = self.cos_table.shape[-1]

        self.full_layers = []
        self.pooled_layers = []
        self.local_layers = []
        for i in range(self.loop_start):
            if not self.layer_is_linear[i]:
                self.full_layers.append(i)
        for i in range(self.loop_start, self.loop_end):
            if not self.layer_is_linear[i]:
                self.full_layers.append(i)
                self.pooled_layers.append(i)
            second = i + self.width if self.indep else i
            if not self.layer_is_linear[second]:
                self.local_layers.append(second)
        for i in range(self.coda_start, self.n_layers):
            if not self.layer_is_linear[i]:
                self.full_layers.append(i)

        self.local_k = {}
        self.local_v = {}
        for phys in self.local_layers:
            self.local_k[phys] = torch.zeros((max_batch, self.win, self.n_kv, self.head_dim), device=self.device, dtype=self.dtype)
            self.local_v[phys] = torch.zeros((max_batch, self.win, self.n_kv, self.head_dim), device=self.device, dtype=self.dtype)

        # Reserve 1 dedicated scratch block (block 0) permanently for idle/dummy slots!
        bytes_per_block = (
            len(self.full_layers) * 2 * BLOCK_SIZE * self.n_kv * self.head_dim * 2
            + len(self.pooled_layers) * BLOCK_SIZE * self.head_dim * 4
        )
        free_bytes, _ = torch.cuda.mem_get_info(self.device)
        if num_blocks is None:
            budget_bytes = int(free_bytes * kv_mem_frac) - 3 * 1024**3  # 3 GiB workspace/CUDA graph headroom
            max_needed = max_batch * self.max_blocks_per_seq + 1
            num_blocks = min(max_needed, max(32, budget_bytes // bytes_per_block))
        self.num_blocks = int(num_blocks)
        self.dummy_block = 0
        self.total_kv_tokens = (self.num_blocks - 1) * BLOCK_SIZE

        self.full_k = {
            i: torch.zeros((self.num_blocks, BLOCK_SIZE, self.n_kv, self.head_dim), device=self.device, dtype=self.dtype)
            for i in self.full_layers
        }
        self.full_v = {
            i: torch.zeros((self.num_blocks, BLOCK_SIZE, self.n_kv, self.head_dim), device=self.device, dtype=self.dtype)
            for i in self.full_layers
        }
        self.pooled_k = {
            i: torch.zeros((self.num_blocks, BLOCK_SIZE, self.head_dim), device=self.device, dtype=torch.float32)
            for i in self.pooled_layers
        }

        self.free_blocks = list(range(self.num_blocks - 1, 0, -1))  # block 0 reserved as dummy_block
        self.slot_blocks = [[] for _ in range(max_batch)]
        self.block_table = torch.zeros((max_batch, self.max_blocks_per_seq), device=self.device, dtype=torch.int32)
        self.seqlens = torch.ones((max_batch,), device=self.device, dtype=torch.int32)  # 1 = safe idle
        self.batch_arange = torch.arange(max_batch, device=self.device, dtype=torch.long)
        self.static_input_ids = torch.zeros((max_batch, 1), device=self.device, dtype=torch.long)
        self.decode_cache_pos = torch.ones((1,), device=self.device, dtype=torch.long)
        self.scores_buf = torch.empty((max_batch, self.max_seq), device=self.device, dtype=torch.float32)
        self.graphs = {}

        self.recurrent = None
        if self.hybrid:
            self._init_full_recurrent_cache()

    def _make_empty_recurrent_cache(self):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DynamicCache
        rcfg = copy(self.cfg)
        types = list(self.cfg.layer_types)
        if not self.indep:
            rcfg.layer_types = types[: self.loop_end] + types[self.loop_start : self.loop_end] + types[self.loop_end :]
        rcfg.num_hidden_layers = len(rcfg.layer_types)
        return Qwen3_5DynamicCache(rcfg), rcfg

    def _init_full_recurrent_cache(self):
        self.recurrent, rcfg = self._make_empty_recurrent_cache()
        # Pre-allocate full [max_batch, ...] conv_states & recurrent_states for all linear layers so any slot can be populated independently!
        for li, ltype in enumerate(rcfg.layer_types):
            if ltype == "linear_attention":
                # Find corresponding physical layer to inspect exact shapes
                if self.indep:
                    phys = li
                elif li < self.loop_end:
                    phys = li
                elif li < self.loop_end + self.width:
                    phys = li - self.width
                else:
                    phys = li - self.width
                mixer = self.model.model.layers[phys].linear_attn
                self.recurrent.conv_states[li] = torch.zeros(
                    (self.max_batch, mixer.conv_dim, mixer.conv_kernel_size),
                    device=self.device, dtype=self.dtype,
                )
                self.recurrent.recurrent_states[li] = torch.zeros(
                    (self.max_batch, mixer.num_v_heads, mixer.head_k_dim, mixer.head_v_dim),
                    device=self.device, dtype=torch.float32,
                )

    @torch.inference_mode()
    def reset_cache(self):
        self.free_blocks = list(range(self.num_blocks - 1, 0, -1))
        self.slot_blocks = [[] for _ in range(self.max_batch)]
        self.block_table.zero_()
        self.seqlens.fill_(1)
        if self.hybrid:
            for st in self.recurrent.conv_states:
                if st is not None:
                    st.zero_()
            for st in self.recurrent.recurrent_states:
                if st is not None:
                    st.zero_()

    def blocks_needed(self, target_len: int) -> int:
        return (target_len + BLOCK_SIZE - 1) // BLOCK_SIZE

    def ensure_blocks_for_slot(self, slot: int, target_len: int) -> bool:
        need = self.blocks_needed(target_len)
        cur = self.slot_blocks[slot]
        if len(cur) >= need:
            return True
        if len(self.free_blocks) < (need - len(cur)):
            return False
        while len(cur) < need:
            blk = self.free_blocks.pop()
            self.block_table[slot, len(cur)] = blk
            cur.append(blk)
        return True

    @torch.inference_mode()
    def free_slot(self, slot: int):
        self.free_blocks.extend(self.slot_blocks[slot])
        self.slot_blocks[slot] = []
        self.block_table[slot].zero_()  # points to dummy_block=0
        self.seqlens[slot] = 1
        if self.hybrid:
            for st in self.recurrent.conv_states:
                if st is not None:
                    st[slot].zero_()
            for st in self.recurrent.recurrent_states:
                if st is not None:
                    st[slot].zero_()

    def _qkv_proj_and_rope(self, layer_idx: int, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        layer = self.model.model.layers[layer_idx]
        attn = layer.self_attn
        xn = _rms_norm(x, layer.input_layernorm.weight, self.eps, plus_one=self.rms_plus_one)
        qkv = F.linear(xn, self.fused_qkv[layer_idx])
        qd, kvd = self.q_dim[layer_idx], self.kv_dim[layer_idx]
        q_raw, k_raw, v_raw = qkv.split([qd, kvd, kvd], dim=-1)
        B, S = x.shape[0], x.shape[1]
        out_gate = None
        if self.has_output_gate and qd == 2 * self.o_in[layer_idx]:
            q_raw, out_gate = q_raw.view(B, S, self.n_heads, 2 * self.head_dim).chunk(2, dim=-1)
            out_gate = out_gate.reshape(B, S, -1)
        q = _rms_norm(q_raw.view(B, S, self.n_heads, self.head_dim), attn.q_norm.weight, self.eps, plus_one=self.rms_plus_one)
        k = _rms_norm(k_raw.view(B, S, self.n_kv, self.head_dim), attn.k_norm.weight, self.eps, plus_one=self.rms_plus_one)
        v = v_raw.view(B, S, self.n_kv, self.head_dim)
        q, k = _apply_rope_single(q, k, cos, sin, partial_dim=self.rot_dim)
        return q, k, v, out_gate

    def _finish_attn_mlp(self, layer_idx: int, hidden: torch.Tensor, ctx: torch.Tensor, out_gate):
        layer = self.model.model.layers[layer_idx]
        B, S = hidden.shape[0], hidden.shape[1]
        vals = ctx.reshape(B, S, -1)
        if out_gate is not None:
            vals = vals * out_gate.sigmoid()
        hidden = hidden + layer.self_attn.o_proj(vals)
        xn = _rms_norm(hidden, layer.post_attention_layernorm.weight, self.eps, plus_one=self.rms_plus_one)
        gu = F.linear(xn, self.fused_gate_up[layer_idx])
        g, u = gu.chunk(2, dim=-1)
        return hidden + layer.mlp.down_proj(F.silu(g) * u)

    def _run_linear_layer(self, layer_idx: int, hidden: torch.Tensor, phase: int, cache_pos: torch.Tensor, rec_cache=None):
        layer = self.model.model.layers[layer_idx]
        mixer = layer.linear_attn
        rec_idx = layer_idx + (self.width if (not self.indep and (phase == 2 or layer_idx >= self.loop_end)) else 0)
        mixer.layer_idx = rec_idx
        xn = _rms_norm(hidden, layer.input_layernorm.weight, self.eps, plus_one=self.rms_plus_one)
        upd = mixer(xn, cache_params=(self.recurrent if rec_cache is None else rec_cache), cache_position=cache_pos, attention_mask=None)
        hidden = hidden + upd
        xn2 = _rms_norm(hidden, layer.post_attention_layernorm.weight, self.eps, plus_one=self.rms_plus_one)
        gu = F.linear(xn2, self.fused_gate_up[layer_idx])
        g, u = gu.chunk(2, dim=-1)
        return hidden + layer.mlp.down_proj(F.silu(g) * u)

    def _write_paged_prefill(self, layer_idx: int, slots: list[int], k: torch.Tensor, v: torch.Tensor, write_pooled: bool):
        L = k.shape[1]
        pk = k.float().mean(dim=2) if write_pooled else None
        n_full = L // BLOCK_SIZE
        rem = L % BLOCK_SIZE
        for b, slot in enumerate(slots):
            blks = self.slot_blocks[slot]
            for bi in range(n_full):
                pb = blks[bi]
                s0, s1 = bi * BLOCK_SIZE, (bi + 1) * BLOCK_SIZE
                self.full_k[layer_idx][pb].copy_(k[b, s0:s1])
                self.full_v[layer_idx][pb].copy_(v[b, s0:s1])
                if write_pooled:
                    self.pooled_k[layer_idx][pb].copy_(pk[b, s0:s1])
            if rem:
                pb = blks[n_full]
                s0 = n_full * BLOCK_SIZE
                self.full_k[layer_idx][pb, :rem].copy_(k[b, s0:L])
                self.full_v[layer_idx][pb, :rem].copy_(v[b, s0:L])
                if write_pooled:
                    self.pooled_k[layer_idx][pb, :rem].copy_(pk[b, s0:L])

    @torch.inference_mode()
    def prefill_slots(self, slots: list[int], input_ids: torch.Tensor) -> torch.Tensor:
        """Prefill one or more equal-length prompts [M, L] directly into arbitrary slots without touching other slots."""
        M, L = input_ids.shape
        assert M == len(slots) and L <= self.max_seq
        for slot in slots:
            if self.slot_blocks[slot]:
                self.free_slot(slot)
            ok = self.ensure_blocks_for_slot(slot, L + 1)
            if not ok:
                raise RuntimeError("Insufficient KV blocks during prefill_slots")

        cos = self.cos_table[:L][None, :, None, :]
        sin = self.sin_table[:L][None, :, None, :]
        pos_1d = torch.arange(L, device=self.device, dtype=torch.long)
        slot_idx_t = torch.tensor(slots, device=self.device, dtype=torch.long)
        bt_sub = self.block_table[slot_idx_t]
        seqlens_zero = torch.zeros((M,), device=self.device, dtype=torch.int32)
        valid = torch.ones((M, L), device=self.device, dtype=torch.bool)
        temp_rec = self._make_empty_recurrent_cache()[0] if self.hybrid else None

        hidden = self.model.model.embed_tokens(input_ids)
        for i in range(self.loop_start):
            if self.layer_is_linear[i]:
                hidden = self._run_linear_layer(i, hidden, 0, pos_1d, rec_cache=temp_rec)
            else:
                q, k, v, og = self._qkv_proj_and_rope(i, hidden, cos, sin)
                ctx = flash_attn_with_kvcache(
                    q, self.full_k[i], self.full_v[i], k=k, v=v,
                    cache_seqlens=seqlens_zero, block_table=bt_sub, causal=True,
                )
                hidden = self._finish_attn_mlp(i, hidden, ctx, og)

        saved_idx, saved_gk, saved_gv = {}, {}, {}
        for phase in (1, 2):
            before = hidden
            for i in range(self.loop_start, self.loop_end):
                phys = i if phase == 1 else (i + self.width if self.indep else i)
                if self.layer_is_linear[phys]:
                    hidden = self._run_linear_layer(phys, hidden, phase, pos_1d, rec_cache=temp_rec)
                    continue
                q, k, v, og = self._qkv_proj_and_rope(phys, hidden, cos, sin)
                if phase == 1:
                    self._write_paged_prefill(i, slots, k, v, write_pooled=True)
                    saved_gk[i], saved_gv[i] = k, v
                    ctx_t, sel = self.glm_mod.sparse_attention(
                        q.transpose(1, 2), (k.transpose(1, 2), v.transpose(1, 2)), valid, pos_1d, self.cfg
                    )
                    saved_idx[i] = sel
                    ctx = ctx_t.transpose(1, 2)
                else:
                    start_w = max(0, L - self.win)
                    ring_pos = torch.arange(start_w, L, device=self.device) % self.win
                    for b, slot in enumerate(slots):
                        self.local_k[phys][slot, ring_pos] = k[b, start_w:L]
                        self.local_v[phys][slot, ring_pos] = v[b, start_w:L]
                    ctx_t, _ = self.glm_mod.sparse_attention(
                        q.transpose(1, 2),
                        (saved_gk[i].transpose(1, 2), saved_gv[i].transpose(1, 2)),
                        valid, pos_1d, self.cfg, saved_idx[i],
                        (k[:, start_w:L].transpose(1, 2), v[:, start_w:L].transpose(1, 2), start_w),
                    )
                    ctx = ctx_t.transpose(1, 2)
                hidden = self._finish_attn_mlp(phys, hidden, ctx, og)
            gn = self.model.gate_norms[phase - 1]
            gate_in = _rms_norm(before, gn.weight, self.gate_eps, plus_one=False)
            gate = self.model.gates[phase - 1](gate_in.to(before.dtype)).float().sigmoid().to(hidden.dtype)
            hidden = before + gate * (hidden - before)
        saved_gk.clear()
        saved_gv.clear()

        for i in range(self.coda_start, self.n_layers):
            if self.layer_is_linear[i]:
                hidden = self._run_linear_layer(i, hidden, 0, pos_1d, rec_cache=temp_rec)
            else:
                q, k, v, og = self._qkv_proj_and_rope(i, hidden, cos, sin)
                ctx = flash_attn_with_kvcache(
                    q, self.full_k[i], self.full_v[i], k=k, v=v,
                    cache_seqlens=seqlens_zero, block_table=bt_sub, causal=True,
                )
                hidden = self._finish_attn_mlp(i, hidden, ctx, og)

        if self.hybrid:
            for li, st in enumerate(temp_rec.conv_states):
                if st is not None:
                    self.recurrent.conv_states[li][slot_idx_t] = st
            for li, st in enumerate(temp_rec.recurrent_states):
                if st is not None:
                    self.recurrent.recurrent_states[li][slot_idx_t] = st

        for slot in slots:
            self.seqlens[slot] = L

        h_last = _rms_norm(hidden[:, -1:, :], self.model.model.norm.weight, self.eps, plus_one=self.rms_plus_one)
        return self.model.lm_head(h_last)  # [M, 1, vocab]

    @torch.inference_mode()
    def _decode_step_impl(self, input_ids: torch.Tensor, cap_blocks: int):
        prev_lens = self.seqlens
        cur_lens = prev_lens + 1
        pos_long = prev_lens.long()
        blk_idx = pos_long >> BLOCK_SHIFT
        blk_off = pos_long & BLOCK_MASK
        phys_blks = self.block_table[self.batch_arange, blk_idx].long()
        ring_slot = pos_long % self.win

        hidden = self.model.model.embed_tokens(input_ids)
        cos = self.cos_table[pos_long][:, None, None, :]
        sin = self.sin_table[pos_long][:, None, None, :]

        for i in range(self.loop_start):
            if self.layer_is_linear[i]:
                hidden = self._run_linear_layer(i, hidden, 0, self.decode_cache_pos)
            else:
                q, k, v, og = self._qkv_proj_and_rope(i, hidden, cos, sin)
                ctx = flash_attn_with_kvcache(
                    q, self.full_k[i], self.full_v[i], k=k, v=v,
                    cache_seqlens=prev_lens, block_table=self.block_table, causal=True,
                )
                hidden = self._finish_attn_mlp(i, hidden, ctx, og)

        saved_idx = {}
        for phase in (1, 2):
            before = hidden
            for i in range(self.loop_start, self.loop_end):
                phys = i if phase == 1 else (i + self.width if self.indep else i)
                if self.layer_is_linear[phys]:
                    hidden = self._run_linear_layer(phys, hidden, phase, self.decode_cache_pos)
                    continue
                q, k, v, og = self._qkv_proj_and_rope(phys, hidden, cos, sin)
                if phase == 1:
                    self.full_k[i][phys_blks, blk_off] = k[:, 0]
                    self.full_v[i][phys_blks, blk_off] = v[:, 0]
                    self.pooled_k[i][phys_blks, blk_off] = k[:, 0].float().mean(dim=1)
                    q_mean = q[:, 0].float().mean(dim=1)
                    scores = paged_pooled_scores(q_mean, self.pooled_k[i], self.block_table, cur_lens, cap_blocks, self.scores_buf)
                    idx = scores.topk(self.topk, dim=-1, sorted=True).indices
                    saved_idx[i] = idx
                    ctx = paged_sparse_gqa_decode(q, self.full_k[i], self.full_v[i], self.block_table, idx, cur_lens, topk=self.topk, win=self.win)
                else:
                    self.local_k[phys][self.batch_arange, ring_slot] = k[:, 0]
                    self.local_v[phys][self.batch_arange, ring_slot] = v[:, 0]
                    ctx = paged_sparse_gqa_decode(
                        q, self.full_k[i], self.full_v[i], self.block_table, saved_idx[i], cur_lens,
                        lk=self.local_k[phys], lv=self.local_v[phys], topk=self.topk, win=self.win,
                    )
                hidden = self._finish_attn_mlp(phys, hidden, ctx, og)
            gn = self.model.gate_norms[phase - 1]
            gate_in = _rms_norm(before, gn.weight, self.gate_eps, plus_one=False)
            gate = self.model.gates[phase - 1](gate_in.to(before.dtype)).float().sigmoid().to(hidden.dtype)
            hidden = before + gate * (hidden - before)

        for i in range(self.coda_start, self.n_layers):
            if self.layer_is_linear[i]:
                hidden = self._run_linear_layer(i, hidden, 0, self.decode_cache_pos)
            else:
                q, k, v, og = self._qkv_proj_and_rope(i, hidden, cos, sin)
                ctx = flash_attn_with_kvcache(
                    q, self.full_k[i], self.full_v[i], k=k, v=v,
                    cache_seqlens=prev_lens, block_table=self.block_table, causal=True,
                )
                hidden = self._finish_attn_mlp(i, hidden, ctx, og)

        self.seqlens.add_(1)
        hidden = _rms_norm(hidden, self.model.model.norm.weight, self.eps, plus_one=self.rms_plus_one)
        return self.model.lm_head(hidden)

    def _cap_blocks_for(self, max_len: int) -> int:
        need = (max_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        for cb in (4, 8, 16, 32, 64, 128, 144, 160):
            if need <= cb and cb <= self.max_blocks_per_seq:
                return cb
        return self.max_blocks_per_seq

    @torch.inference_mode()
    def decode_step(self, input_ids: torch.Tensor, max_active_len: int) -> torch.Tensor:
        cap_blocks = self._cap_blocks_for(max_active_len)
        if not self.use_cudagraph:
            return self._decode_step_impl(input_ids, cap_blocks)

        if cap_blocks not in self.graphs:
            saved_seqlens = self.seqlens.clone()
            self.static_input_ids.copy_(input_ids)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    self.seqlens.copy_(saved_seqlens)
                    _ = self._decode_step_impl(self.static_input_ids, cap_blocks)
            torch.cuda.current_stream().wait_stream(s)
            self.seqlens.copy_(saved_seqlens)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self._decode_step_impl(self.static_input_ids, cap_blocks)
            self.graphs[cap_blocks] = (g, out)
            self.seqlens.copy_(saved_seqlens)

        self.static_input_ids.copy_(input_ids)
        g, out = self.graphs[cap_blocks]
        g.replay()
        return out


@torch.inference_mode()
def verify_glm54_paged_parity(hf_model, sample_prompt_ids: list[int], max_batch: int, use_cudagraph: bool, kv_mem_frac: float = 0.82, max_seq: int = 33792):
    """Capture HF baseline logprobs on sample_prompt_ids, build GLM54PagedEngine (freeing unfused weights), and verify KL <= 0.003."""
    prefix = sample_prompt_ids[: min(len(sample_prompt_ids), 256)]
    if len(prefix) < 16:
        prefix = (prefix * 16)[:64]
    # Generate 3 greedy continuation tokens from HF as realistic test steps
    x = torch.tensor([prefix], device="cuda", dtype=torch.long)
    cache = None
    ref_lps = []
    follow = []
    for _ in range(3):
        y = hf_model(x, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = y.past_key_values
        lp = y.logits[0, -1].float().log_softmax(-1).cpu()
        ref_lps.append(lp)
        nxt = int(lp.argmax(-1).item())
        follow.append(nxt)
        x = torch.tensor([[nxt]], device="cuda", dtype=torch.long)
    del cache
    ref = torch.stack(ref_lps)

    engine = GLM54PagedEngine(
        hf_model, max_batch=max_batch, max_seq=max_seq,
        use_cudagraph=use_cudagraph, free_unfused=True, kv_mem_frac=kv_mem_frac,
    )
    engine.reset_cache()
    logits0 = engine.prefill_slots([0], torch.tensor([prefix], device="cuda", dtype=torch.long))
    cand_lps = [logits0[0, -1].float().log_softmax(-1).cpu()]
    next_in = torch.zeros((max_batch, 1), device="cuda", dtype=torch.long)
    for step_idx, tok_id in enumerate(follow[:-1]):
        for s in range(1, max_batch):
            engine.seqlens[s] = 1
        next_in[0, 0] = int(tok_id)
        engine.ensure_blocks_for_slot(0, len(prefix) + step_idx + 2)
        lg = engine.decode_step(next_in, len(prefix) + step_idx + 2)
        cand_lps.append(lg[0, -1].float().log_softmax(-1).cpu())
    cand = torch.stack(cand_lps)
    engine.reset_cache()

    kl = (ref.exp() * (ref - cand)).sum(-1).clamp_min(0.0)
    diffs = (ref.exp() - cand.exp()).abs().amax(-1)
    top1 = float((ref.argmax(-1) == cand.argmax(-1)).float().mean())
    ok = bool(
        torch.isfinite(cand).all()
        and float(kl.mean()) <= 0.002
        and float(kl.max()) <= 0.005
        and float(diffs.max()) <= 0.035
        and top1 == 1.0
    )
    report = dict(
        passed=ok,
        method=f"glm54_paged_cb_b{max_batch}_{'cg' if use_cudagraph else 'nocg'}",
        max_kl=float(kl.max()),
        max_abs_p=float(diffs.max()),
        top1_match=top1,
        per_step_kl=kl.tolist(),
        kv_pool_tokens=engine.total_kv_tokens,
        num_blocks=engine.num_blocks,
    )
    if not ok:
        raise ValueError(f"GLM54PagedEngine failed startup parity gate: {report}")
    return engine, report


def _sample_top_p(logits_2d: torch.Tensor, generators: list[torch.Generator], top_p: float = 0.7) -> list[int]:
    """Exact temperature=1.0, top_p=0.7 per-slot sampling matching sft801.infer / hf_optim."""
    probs, order = logits_2d.float().softmax(-1).sort(descending=True)
    probs.masked_fill_(probs.cumsum(-1) - probs >= top_p, 0.0)
    out = []
    for j, g in enumerate(generators):
        idx = torch.multinomial(probs[j], 1, generator=g)
        out.append(int(order[j, idx[0]].item()))
    return out


@torch.inference_mode()
def generate_continuous_batch(
    engine: GLM54PagedEngine,
    items: list[dict],
    stop_set: set[int],
    on_complete,
    on_progress=None,
    admit_reserve_blocks: int = 32,
):
    """Run arbitrary list of request dicts {q, repeat, seed, pids, budget} using full continuous batching.

    Calls `on_complete(item, tokens, ended)` immediately as each request finishes (zero straggler waste!).
    """
    B = engine.max_batch
    engine.reset_cache()
    # Sort pending by prompt length so initial batch prefills can share lengths efficiently
    pending = deque(items)
    slots: list[dict | None] = [None] * B
    next_tokens = torch.zeros((B, 1), device=engine.device, dtype=torch.long)

    total_items = len(items)
    completed = 0
    produced = 0
    preemptions = 0
    t_start = t_last = time.monotonic()

    def admit_into_free_slots():
        nonlocal completed, produced
        free_s = [s for s in range(B) if slots[s] is None]
        if not free_s or not pending:
            return
        # Group up to min(len(free_s), 8) equal-length pending requests for fast batched prefill
        while free_s and pending:
            head = pending[0]
            need_blks = engine.blocks_needed(len(head["pids"]) + 1)
            # Always admit if no slots are active (avoid deadlock); otherwise respect KV watermark
            active_cnt = sum(1 for x in slots if x is not None)
            if active_cnt > 0 and len(engine.free_blocks) < need_blks + admit_reserve_blocks:
                break
            # Collect batch of equal-length prompts up to micro_batch=4
            batch_items = [pending.popleft()]
            L0 = len(batch_items[0]["pids"])
            cap = min(4, len(free_s))
            while len(batch_items) < cap and pending and len(pending[0]["pids"]) == L0:
                if active_cnt + len(batch_items) > 0 and len(engine.free_blocks) < (len(batch_items) + 1) * need_blks + admit_reserve_blocks:
                    break
                batch_items.append(pending.popleft())

            chosen_slots = [free_s.pop(0) for _ in range(len(batch_items))]
            inp = torch.tensor([it["pids"] for it in batch_items], device=engine.device, dtype=torch.long)
            logits = engine.prefill_slots(chosen_slots, inp)[:, -1, :]
            gens = [torch.Generator(device=engine.device).manual_seed(int(it["seed"])) for it in batch_items]
            toks0 = _sample_top_p(logits, gens, top_p=0.7)
            for s, it, g, t0 in zip(chosen_slots, batch_items, gens, toks0):
                produced += 1
                ended = t0 in stop_set
                if ended or it["budget"] <= 1:
                    engine.free_slot(s)
                    on_complete(it, [t0], ended)
                    completed += 1
                    free_s.append(s)
                else:
                    slots[s] = dict(item=it, gen=g, tokens=[t0], seq_len=len(it["pids"]))
                    next_tokens[s, 0] = t0

    def ensure_blocks_or_preempt():
        nonlocal preemptions
        while True:
            need_total = 0
            for s, st in enumerate(slots):
                if st is None:
                    continue
                target_len = st["seq_len"] + 2  # current token + next
                cur_cap = len(engine.slot_blocks[s]) * BLOCK_SIZE
                if cur_cap < target_len:
                    need_total += engine.blocks_needed(target_len) - len(engine.slot_blocks[s])
            if need_total <= len(engine.free_blocks):
                for s, st in enumerate(slots):
                    if st is not None:
                        ok = engine.ensure_blocks_for_slot(s, st["seq_len"] + 2)
                        assert ok
                return
            # Preempt the active slot with the fewest generated tokens (minimum wasted compute)
            victim = min((s for s, st in enumerate(slots) if st is not None), key=lambda s: len(slots[s]["tokens"]))
            v_item = slots[victim]["item"]
            engine.free_slot(victim)
            slots[victim] = None
            pending.appendleft(v_item)
            preemptions += 1
            print(f"[glm54_cb] KV backpressure: preempted q={v_item['q']} r={v_item['repeat']} (free_blocks={len(engine.free_blocks)}, preemptions={preemptions})", flush=True)

    admit_into_free_slots()
    while any(st is not None for st in slots) or pending:
        if not any(st is not None for st in slots):
            admit_into_free_slots()
            if not any(st is not None for st in slots):
                break

        ensure_blocks_or_preempt()
        # Keep idle slots pinned to seqlen=1 on dummy block 0 so CUDA Graph stays safe
        max_active_len = 2
        for s, st in enumerate(slots):
            if st is None:
                engine.seqlens[s] = 1
                next_tokens[s, 0] = 0
            else:
                if st["seq_len"] + 1 > max_active_len:
                    max_active_len = st["seq_len"] + 1

        logits_all = engine.decode_step(next_tokens, max_active_len)[:, -1, :]  # [B, vocab]

        # Sample ONLY active slots!
        active_slots = [s for s, st in enumerate(slots) if st is not None]
        active_idx = torch.tensor(active_slots, device=engine.device, dtype=torch.long)
        active_gens = [slots[s]["gen"] for s in active_slots]
        sampled_toks = _sample_top_p(logits_all.index_select(0, active_idx), active_gens, top_p=0.7)

        freed_any = False
        for s, tok_id in zip(active_slots, sampled_toks):
            st = slots[s]
            st["tokens"].append(tok_id)
            st["seq_len"] += 1
            produced += 1
            ended = tok_id in stop_set
            if ended or len(st["tokens"]) >= st["item"]["budget"]:
                it = st["item"]
                toks = st["tokens"]
                engine.free_slot(s)
                slots[s] = None
                on_complete(it, toks, ended)
                completed += 1
                freed_any = True
            else:
                next_tokens[s, 0] = tok_id

        if freed_any or (pending and any(st is None for st in slots)):
            admit_into_free_slots()

        now = time.monotonic()
        if on_progress is not None and (now - t_last >= 30.0 or completed == total_items):
            active_now = sum(1 for st in slots if st is not None)
            kv_used_pct = 100.0 * (1.0 - len(engine.free_blocks) / max(1, engine.num_blocks - 1))
            on_progress(
                completed=completed,
                target=total_items,
                produced=produced,
                tps=produced / max(0.001, now - t_start),
                active_slots=active_now,
                kv_used_pct=round(kv_used_pct, 1),
                preemptions=preemptions,
            )
            t_last = now

    return dict(
        completed=completed,
        produced=produced,
        elapsed_sec=round(time.monotonic() - t_start, 2),
        tps=round(produced / max(0.001, time.monotonic() - t_start), 2),
        preemptions=preemptions,
    )
