"""Interpreter and extension locations for Method 1 training, inference, and scoring."""
import os
import sys
from pathlib import Path

COMMON = Path(__file__).resolve().parent
REPO_ROOT = COMMON.parents[1]
ASSET_ROOT = Path(os.getenv("LOOP_ROOT", str(REPO_ROOT)))
INK_ENV = Path(os.getenv("LOOP_INK_ENV", str(ASSET_ROOT / "env")))
NB_DEPS = Path(os.getenv("LOOP_NB_DEPS", str(ASSET_ROOT / "env/nb-deps")))


def environment(tag, purpose):
    env = os.environ.copy()
    modern = purpose == "generate" or (purpose == "train" and tag == "ink")
    python = env.get("LOOP_PYTHON", sys.executable)
    paths = [COMMON, REPO_ROOT / "Model"]
    if tag == "ink":
        paths.extend([
            REPO_ROOT / "Model/Inkling-2-Mini-Base/engine",
            REPO_ROOT / "Model/Inkling-2-Mini-Base/conversion",
            Path(env.get("INK2_DEPS", INK_ENV / "ink-deps")),
            Path(env.get("INK2_AUTOMODEL", INK_ENV / "Automodel-full")),
        ])
    if tag == "nb" and purpose == "train" and NB_DEPS.exists():
        paths.append(NB_DEPS)
    if purpose == "score":
        paths = [COMMON, COMMON / "eval_trainprompt", REPO_ROOT / "loop-growth-sft"]
    env["PYTHONPATH"] = os.pathsep.join([*map(str, paths), env.get("PYTHONPATH", "")])
    env["PATH"] = str(Path(python).parent) + ":/usr/local/cuda/bin:" + env["PATH"]
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
        VLLM_NO_USAGE_STATS="1",
    )
    if tag == "ink" and modern:
        env.setdefault("TRITON_CACHE_DIR", f"/tmp/loop801-{os.getuid()}-ink/triton")
    if purpose == "train":
        env.pop("ACCELERATE_USE_FSDP", None)
        env.pop("ACCELERATE_USE_DEEPSPEED", None)
    return python, env
