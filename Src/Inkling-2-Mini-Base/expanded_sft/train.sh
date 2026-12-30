#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
exec python3 "$here/../../_common/launch_train.py" "$here/../../../Config/Inkling-2-Mini-Base/expanded_sft/recipe.json" "$@"
