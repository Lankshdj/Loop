"""Path resolver for Inkling-2-Mini-Base (Shared & Expanded Recipe-A training and R5 inference).

Resolves code paths relative to this repository root while honoring explicit `LOOP_ROOT` / `INK2_*`
environment overrides for external weights, datasets, and Automodel/ink-deps overlays.
"""
import os
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parent
REPO_ROOT = WORK.parents[2]


def _first_existing(*candidates: str | Path) -> Path:
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.exists():
            return p
    return Path(candidates[0])


def _detect_asset_root() -> Path:
    for env_key in ("INK2_LOOP_ROOT", "LOOP_ROOT"):
        if os.environ.get(env_key):
            return Path(os.environ[env_key]).resolve()
    return REPO_ROOT


LOOP_ROOT = _detect_asset_root()
AUTOMODEL_DIR = _first_existing(
    os.environ.get("INK2_AUTOMODEL", ""),
    REPO_ROOT / "env/Automodel-full",
    LOOP_ROOT / "env/Automodel-full",
)
INK_DEPS_DIR = _first_existing(
    os.environ.get("INK2_DEPS", ""),
    REPO_ROOT / "env/ink-deps",
    LOOP_ROOT / "env/ink-deps",
)
MODEL_DIR = REPO_ROOT / "Model"
SRC_COMMON_DIR = REPO_ROOT / "Src/_common"
LOCAL_TEXT_DIR = REPO_ROOT / "Model/Inkling-2-Mini-Base/text"
CONVERSION_DIR = REPO_ROOT / "Model/Inkling-2-Mini-Base/conversion"

BASE_RAW = Path(
    os.environ.get("INK2_BASE_RAW", str(LOOP_ROOT / "Checkpoints/Inkling-2-Mini-Base/base"))
).resolve()
TEXT_INIT = Path(
    os.environ.get("INK2_TEXT_INIT", str(LOOP_ROOT / "Checkpoints/Inkling-2-Mini-Base/text-init"))
).resolve()
TOKENIZER_PATH = BASE_RAW / "tokenizer.json"
DATA_INK = Path(os.environ.get("INK2_DATA_801", str(LOOP_ROOT / "Data/801/ink")))
SFT_CFG_PATH = Path(os.environ.get("INK2_SFT_CFG", str(REPO_ROOT / "Config/sft.json")))

DEFAULT_TRAIN_RUN_ROOT = Path(
    os.environ.get(
        "INK2_TRAIN_RUN_ROOT",
        str(LOOP_ROOT / "Outputs/runs/Inkling-2-Mini-Base/recipe_a"),
    )
)
DEFAULT_TRAIN_CKPT_ROOT = Path(
    os.environ.get(
        "INK2_TRAIN_CKPT_ROOT",
        str(LOOP_ROOT / "Checkpoints/runs/Inkling-2-Mini-Base/recipe_a"),
    )
)
DEFAULT_EVAL_OUT_DIR = Path(
    os.environ.get(
        "INK2_EVAL_OUT_DIR",
        str(LOOP_ROOT / "Outputs/runs/eval_trainprompt/Inkling-2-Mini-Base"),
    )
)


def setup_sys_path() -> None:
    """Insert bundled engine, conversion, Automodel, ink-deps, repo Model, and Src/_common."""
    for p in (
        AUTOMODEL_DIR,
        INK_DEPS_DIR,
        MODEL_DIR,
        SRC_COMMON_DIR,
        CONVERSION_DIR,
        WORK,
    ):
        sp = str(p)
        if p.exists() and sp not in sys.path:
            sys.path.insert(0, sp)


def resolve_moe_tune_json(precision: str) -> Path:
    """Locate the MoE Triton config JSON cleanly from repo engine/moe_tune or override dir."""
    env_dir = os.environ.get("INK2_MOE_TUNE_DIR", "")
    fname = f"h200_moe_tune_{precision}.json"
    cands = []
    if env_dir:
        cands.append(Path(env_dir) / fname)
    cands.append(WORK / "moe_tune" / fname)
    for c in cands:
        if c.is_file():
            return c
    raise FileNotFoundError(f"Could not locate {fname}; searched: {[str(x) for x in cands]}")
