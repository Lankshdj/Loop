#!/usr/bin/env bash
# One GPU. Each listed variant generates and scores two tokens on one real question per benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
model=$1
dest=$2
shift 2
: "${QWEN_PY:=python3}"
: "${SCORE_PY:=python3}"
: "${QWEN_BASE_ROOT:=$PWD/LoopRes/checkpoints}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p "$dest"
export HF_MODULES_CACHE="${TMPDIR:-/tmp}/qwen801-modules-$$"
for variant in "$@"; do
    source_args=(--init-model "$model" --variant "$variant")
    if [[ "$variant" == original && "$model" != Qwen3.5* ]]; then
        source_args=(--checkpoint "$QWEN_BASE_ROOT/$model")
    fi
    placement=()
    PYTHONPATH="${TRANSFORMERS_OVERLAY:+$TRANSFORMERS_OVERLAY:}$PWD:$PWD/LoopRes" "$QWEN_PY" -u -m sft801.benchmarks generate \
        "${source_args[@]}" "${placement[@]}" --smoke --output "$dest/$variant"
    PYTHONPATH="$PWD" "$SCORE_PY" -u -m sft801.benchmarks score --output "$dest/$variant"
done
