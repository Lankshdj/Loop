#!/usr/bin/env bash
# Distributed Launcher for Inkling-2-Mini-Base Recipe A (Shared & Expanded)
#
# Usage:
#   bash launch_recipe_a.sh <JOB_NAME> <MODE: shared|expanded> <NNODES> <PHASE: smoke|bench|full> [PORT=29930] [EXTRA_ARGS...]
#
# Exact Recipe A Defaults (5-epoch paper setup, truncated cosine peak_lr=2.0e-5 -> 1.576e-6 at step 2,045):
#   BS=32, 5 epochs (2,045 steps), warmup=196 steps, lr_decay_steps=2,454 (min_lr=0.0 -> 1.576e-6 at step 2,045),
#   peak_lr=2.0e-5, router_lr=1.0e-5 (0.5x),
#   FP32MasterBF16AdamW (betas=(0.9,0.95), wd=0.01 on 2D+ only, exact 32-bit IEEE-754 master weights),
#   grad_clip=1.0 with exact Automodel EP gradient scaling (1/ep_size on expert axis), ctrl_token_weight=8.0,
#   per-epoch model-only checkpoints ep1..ep5 + best + atomic rolling latest (with full optimizer state)
set -euo pipefail

JOB_NAME="$1"
MODE="$2"
NNODES="$3"
PHASE="${4:-full}"
PORT="${5:-29930}"
shift $(( $# >= 5 ? 5 : $# )) || true

WORK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$WORK/../.." && pwd)"
ASSET_ROOT="${LOOP_ROOT:-$REPO_ROOT}"
export PYTHON="${PYTHON:-${LOOP_PYTHON:-python3}}"
export RUN_ROOT="${RUN_ROOT:-$ASSET_ROOT/Outputs/runs/Inkling-2-Mini-Base/recipe_a}"
export CKPT_ROOT="${CKPT_ROOT:-$ASSET_ROOT/Checkpoints/runs/Inkling-2-Mini-Base/recipe_a}"
LOGDIR="${RUN_ROOT}/${MODE}/${PHASE}/logs_${JOB_NAME}"
mkdir -p "$LOGDIR"

NODE_RANK="${NODE_RANK:-${RANK:-0}}"
if [[ "$NNODES" -eq 1 ]]; then
  MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
  NODE_RANK=0
else
  : "${MASTER_ADDR:?set MASTER_ADDR for multi-node training}"
fi

WORLD_SIZE=$(( NNODES * 8 ))
if [[ "$MODE" == "expanded" && "$WORLD_SIZE" -lt 16 ]]; then
  echo "[ERROR] Expanded 51.26B on A100-80GB requires >= 16 GPUs (NNODES >= 2)." >&2
  exit 1
fi

# Topology-aware A100-80GB (SM80) defaults (strictly <= 74 GiB worst-case 32K bucket!)
if [[ "$MODE" == "shared" ]]; then
  if [[ "$WORLD_SIZE" -le 16 ]]; then
    DEFAULT_EP="${EP_SIZE:-4}"
    DEFAULT_RS_D="${RESHARD_DENSE:-0}"
    DEFAULT_RS_M="${RESHARD_MOE:-1}"
    DEFAULT_REUSE="${REUSE_ATTN:-global_only}"
    DEFAULT_DEFER="${DEFER_SYNC:-none}"
    DEFAULT_CE="${CE_CHUNK:-2048}"
  else
    # 32x A100-80GB (4 nodes): EP=2 stays 100% intra-node NVLink (+27.3% faster than EP=4), ~52 GiB alloc / ~63 GiB smi!
    DEFAULT_EP="${EP_SIZE:-2}"
    DEFAULT_RS_D="${RESHARD_DENSE:-0}"
    DEFAULT_RS_M="${RESHARD_MOE:-1}"
    DEFAULT_REUSE="${REUSE_ATTN:-global_only}"
    DEFAULT_DEFER="${DEFER_SYNC:-none}"
    DEFAULT_CE="${CE_CHUNK:-2048}"
  fi
else
  # Expanded 51.26B with FP32MasterBF16AdamW on 32x 80GB GPUs (4 nodes):
  # EP=8 stays intra-node; reuse_attn=none reduces peak activation memory.
  DEFAULT_EP="${EP_SIZE:-8}"
  DEFAULT_RS_D="${RESHARD_DENSE:-0}"
  DEFAULT_RS_M="${RESHARD_MOE:-1}"
  DEFAULT_REUSE="${REUSE_ATTN:-none}"
  DEFAULT_DEFER="${DEFER_SYNC:-none}"
  DEFAULT_CE="${CE_CHUNK:-2048}"
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/inkling2_triton_${JOB_NAME}_n${NODE_RANK}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/inkling2_inductor_${JOB_NAME}_n${NODE_RANK}}"

exec > >(tee -a "$LOGDIR/node${NODE_RANK}.log") 2>&1
echo "=== [inkling2_recipe_a] job=$JOB_NAME mode=$MODE phase=$PHASE nnodes=$NNODES world=$WORLD_SIZE node_rank=$NODE_RANK master=$MASTER_ADDR at $(date -u) ==="
if [[ "$NODE_RANK" == "0" ]]; then
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
  df -h "$LOGDIR"
fi

"$PYTHON" -m torch.distributed.run \
  --nnodes="$NNODES" --nproc_per_node=8 \
  --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$PORT" \
  "$WORK/train_inkling2_recipe_a.py" \
  --mode "$MODE" \
  --phase "$PHASE" \
  --global_batch "${GLOBAL_BATCH:-32}" \
  --epochs "${EPOCHS:-5}" \
  --peak_lr "${PEAK_LR:-2.0e-5}" \
  --min_lr "${MIN_LR:-0.0}" \
  --lr_decay_steps "${LR_DECAY_STEPS:-2454}" \
  --warmup_steps "${WARMUP_STEPS:-196}" \
  --router_lr_mult "${ROUTER_LR_MULT:-0.5}" \
  --weight_decay "${WEIGHT_DECAY:-0.01}" \
  --grad_clip "${GRAD_CLIP:-1.0}" \
  --ctrl_token_weight "${CTRL_TOKEN_WEIGHT:-8.0}" \
  --opt_moment_dtype "${OPT_MOMENT_DTYPE:-bf16}" \
  --ep_size "$DEFAULT_EP" \
  --mb "${MB:-1}" \
  --attn_preset auto \
  --vram_cap "${VRAM_CAP:-auto}" \
  --reshard_dense "$DEFAULT_RS_D" \
  --reshard_moe "$DEFAULT_RS_M" \
  --defer_sync "$DEFAULT_DEFER" \
  --reuse_attn "$DEFAULT_REUSE" \
  --ac_mode "${AC_MODE:-full}" \
  --ce_chunk "$DEFAULT_CE" \
  --bucket_scope ep \
  --fast_ep_comm 1 \
  --eval_steps "${EVAL_STEPS:-200}" \
  --save_steps "${SAVE_STEPS:-200}" \
  --save_every_epoch "${SAVE_EVERY_EPOCH:-1}" \
  --latest_has_opt "${LATEST_HAS_OPT:-auto}" \
  --run_root "$RUN_ROOT" \
  --ckpt_root "$CKPT_ROOT" \
  "$@"

echo "=== [inkling2_recipe_a] job=$JOB_NAME mode=$MODE phase=$PHASE node=$NODE_RANK DONE at $(date -u) ==="
