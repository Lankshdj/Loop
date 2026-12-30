#!/usr/bin/env bash
# Run once on each allocated node (2 nodes x 8 GPUs for the full recipe).
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root:$root/LoopRes${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${TRANSFORMERS_OVERLAY:-}" && -d "$TRANSFORMERS_OVERLAY" ]]; then
    export PYTHONPATH="$TRANSFORMERS_OVERLAY:$PYTHONPATH"
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_MODULES_CACHE=${HF_MODULES_CACHE:-/tmp/loop-growth-hf-modules}
py=${PYTHON:-python3}
exec "$py" -m torch.distributed.run --nnodes=2 --nproc_per_node=8 \
    --node_rank="${NODE_RANK:?set NODE_RANK to 0..1}" --master_addr="${MASTER_ADDR:?set MASTER_ADDR}" \
    --master_port="${MASTER_PORT:-29671}" -m sft801.train "$@"
