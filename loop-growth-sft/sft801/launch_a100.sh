#!/usr/bin/env bash
# Run on every allocated node with the same model, variant and output directory.
set -euo pipefail
model=${1:?usage: launch_a100.sh MODEL VARIANT --output PATH}
variant=${2:?supply a training variant}
shift 2
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root:$root/LoopRes${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n "${TRANSFORMERS_OVERLAY:-}" && -d "$TRANSFORMERS_OVERLAY" ]]; then
    export PYTHONPATH="$TRANSFORMERS_OVERLAY:$PYTHONPATH"
fi
if [[ "$model" == Qwen3.5-2B-Base && -n "${FLA_PATH:-}" ]]; then
    export PYTHONPATH="$FLA_PATH:$PYTHONPATH"
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
args=(--standalone --nnodes=1)
if [[ "$model" != Qwen3.5-2B-Base ]]; then
    args=(--nnodes=2 --node_rank="${NODE_RANK:?set NODE_RANK to 0 or 1}" --master_addr="${MASTER_ADDR:?set MASTER_ADDR}" --master_port="${MASTER_PORT:-29671}")
fi
exec "${PYTHON:-python3}" -m torch.distributed.run "${args[@]}" --nproc_per_node=8 \
    -m sft801.train --a100 --model "$model" --variant "$variant" "$@"
