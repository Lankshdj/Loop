from pathlib import Path
import os
import json

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "Config"
ARCHITECTURES = ROOT / "Model"
ASSET_ROOT = Path(os.environ.get("LOOP_ROOT", str(ROOT))).resolve()
MODELS = ASSET_ROOT / "Checkpoints"
DATA = ASSET_ROOT / "Data"
RUNS = Path(os.environ.get("LOOP_RUNS", ASSET_ROOT / "Outputs" / "runs")).resolve()
NAMES = {
    "o14": "Ouro-1.4B-Base",
    "o26": "Ouro-2.6B-Base",
    "nb": "Nanbeige4.2-3B-Base",
    "ink": "Inkling-2-Mini-Base",
}
SFT = json.loads((CONFIG / "sft.json").read_text())
EVALUATION = json.loads((CONFIG / "evaluation.json").read_text())


def checkpoint_run(run_dir):
    """Keep custom LOOP_RUNS archives resumable at their original paths."""
    if "LOOP_RUNS" in os.environ and "LOOP_CHECKPOINT_RUNS" not in os.environ:
        return run_dir
    root = Path(os.environ.get("LOOP_CHECKPOINT_RUNS", MODELS / "runs")).resolve()
    return root / run_dir.relative_to(RUNS)


def atom(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n")
    tmp.replace(path)
