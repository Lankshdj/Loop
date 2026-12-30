"""Commit multi-rank checkpoints before rotation, and reuse verified final-step exports."""
import json
import os
import re
from pathlib import Path

from transformers import Trainer


def committed_paths(directory):
    completed=[]
    for path in directory.glob("checkpoint-*"):
        match=re.fullmatch(r"checkpoint-(\d+)",path.name)
        marker=path/"save_complete.json"
        if match and marker.is_file():
            step=int(match.group(1))
            if json.loads(marker.read_text())["step"]==step:
                completed.append((step,path))
    return [str(path) for _,path in sorted(completed)]


def require_training_state(path, world_size, sharded_optimizer):
    if sharded_optimizer:
        manifest = json.loads((path/"local_optimizer.json").read_text())
        step = int(path.name.removeprefix("checkpoint-"))
        if manifest != {"step": step, "world": world_size}:
            raise ValueError(f"Optimizer layout or step mismatch in {path}")
        required = [f"optimizer-rank-{rank:03d}.pt" for rank in range(world_size)]
    else:
        required = ["optimizer.pt"]
    required.append("scheduler.pt")
    required.extend([f"rng_state_{rank}.pth" for rank in range(world_size)]
                    if world_size > 1 else ["rng_state.pth"])
    for name in required:
        file = path / name
        if not file.is_file() or file.stat().st_size == 0:
            raise RuntimeError(f"Incomplete training checkpoint: {file}")


def committed_checkpoint(directory, world_size, sharded_optimizer):
    paths=committed_paths(directory)
    if paths:
        require_training_state(Path(paths[-1]), world_size, sharded_optimizer)
        return paths[-1]
    return None


def link_export(source,destination):
    paths=[p for p in source.iterdir() if p.is_file() and (
        p.suffix in {".safetensors",".txt",".py",".model",".tiktoken",".jinja"}
        or p.suffix==".json" and p.name not in {"trainer_state.json","save_complete.json","local_optimizer.json","optimizer_archived.json"})]
    assert any(p.suffix==".safetensors" for p in paths),source
    destination.mkdir(parents=True,exist_ok=True)
    for path in paths:
        dest=destination/path.name
        if dest.exists() and dest.samefile(path):
            continue
        temp=dest.with_suffix(dest.suffix+".linking")
        temp.unlink(missing_ok=True)
        os.link(path,temp)
        temp.replace(dest)


class SuiteTrainer(Trainer):
    def _sorted_checkpoints(self,output_dir=None,checkpoint_prefix="checkpoint",use_mtime=False):
        assert checkpoint_prefix=="checkpoint"
        paths=committed_paths(Path(output_dir or self.args.output_dir))
        best=self.state.best_model_checkpoint
        if best in paths[:-1]:
            paths.remove(best);paths.insert(len(paths)-1,best)
        return paths

    def _rotate_checkpoints(self,use_mtime=False,output_dir=None):
        # Trainer normally rotates on rank 0 while other ranks may still be writing.
        self._rotation=(use_mtime,output_dir)

    def _save_checkpoint(self,model,trial):
        self._rotation=None
        super()._save_checkpoint(model,trial)
        self.accelerator.wait_for_everyone()
        if self.is_world_process_zero():
            step=self.state.global_step
            directory=Path(self._get_output_dir(trial=trial))/f"checkpoint-{step}"
            assert json.loads((directory/"trainer_state.json").read_text())["global_step"]==step
            assert any(directory.glob("*.safetensors"))
            require_training_state(directory, self.args.world_size, self.is_fsdp_enabled)
            marker=directory/"save_complete.json"
            temp=marker.with_suffix(".tmp")
            temp.write_text(json.dumps({"step":step}));temp.replace(marker)
            if self._rotation:
                # Apply compact rotation only here. Transformers performs a separate
                # end-of-training cleanup for save_total_limit=1 that deletes the final nonbest checkpoint.
                limit=self.args.save_total_limit
                try:
                    if getattr(self,'compact_best_optimizer',False):
                        self.args.save_total_limit=1
                    super()._rotate_checkpoints(*self._rotation)
                finally:
                    self.args.save_total_limit=limit
        self.accelerator.wait_for_everyone()
