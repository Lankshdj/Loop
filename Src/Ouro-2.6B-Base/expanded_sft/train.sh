#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$here/../../_common/launch_train.py" "$here/../../../Config/Ouro-2.6B-Base/expanded_sft/recipe.json" "$@"
