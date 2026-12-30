"""Keep the best validation model separate from the resumable checkpoint."""
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

from transformers import TrainerCallback


from layout import SFT

PEAK_LR = SFT["peak_lr"]
MIN_LR_RATE = SFT["min_lr_rate"]
BEST_META = "BEST_VALIDATION.json"


class BestValidationModel(TrainerCallback):
    def __init__(self, destination, trainer):
        self.destination = Path(destination)
        self.trainer = trainer
        self.path = self.destination / "best_val_model"

    def current(self):
        if self.path.is_symlink() or self.path.exists():
            return json.loads((self.path / BEST_META).read_text())
        return None

    def save_if_improved(self, step, loss):
        if not math.isfinite(loss):
            return False
        previous = self.current()
        if previous is not None and loss >= previous["eval_loss"]:
            return False
        temp = Path(tempfile.mkdtemp(prefix=".best-val-tmp-", dir=self.destination))
        unique = temp.name.removeprefix(".best-val-tmp-")
        version = self.destination / f"best_val_step_{step:04d}_{unique}"
        link = self.destination / f".{version.name}.link"
        try:
            self.trainer.save_model(output_dir=str(temp), _internal_call=True)
            (temp / "training_args.bin").unlink(missing_ok=True)
            assert any(temp.glob("*.safetensors"))
            assert all((temp / name).is_file() for name in ("config.json", "tokenizer.json"))
            assert not any(
                name.startswith(("optimizer", "scheduler", "rng_state", "trainer_state"))
                for name in (f.name for f in temp.iterdir())
            )
            meta = dict(step=int(step), eval_loss=float(loss), optimizer_saved=False)
            (temp / BEST_META).write_text(json.dumps(meta, indent=2) + "\n")
            temp.rename(version)
            link.symlink_to(version.name, target_is_directory=True)
            link.replace(self.path)
        finally:
            link.unlink(missing_ok=True)
            if temp.is_dir():
                shutil.rmtree(temp)
        for older in self.destination.glob("best_val_step_*"):
            if older != version and not older.is_symlink() and (older / BEST_META).is_file():
                shutil.rmtree(older)
        return True

    def on_evaluate(self, args, state, control, metrics=None, **_):
        if state.is_world_process_zero and metrics is not None and "eval_loss" in metrics:
            step, loss = state.global_step, float(metrics["eval_loss"])
            if self.save_if_improved(step, loss):
                print(f"BEST_VALIDATION_MODEL step={step} eval_loss={loss:.9g} path={self.path}", flush=True)
        # The active jobs use DDP. Only rank zero writes the model, and ranks
        # must start the next forward/checkpoint together.
        self.trainer.accelerator.wait_for_everyone()
