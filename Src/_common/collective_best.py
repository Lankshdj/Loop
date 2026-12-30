import math
import json, os, shutil, tempfile, time
import torch
from pathlib import Path
from transformers import TrainerCallback
from layout import atom

class CollectiveBest(TrainerCallback):
    def __init__(self,dest,trainer):
        self.dest=dest
        self.path=dest/'best_val_model'
        self.trainer=trainer
    def current(self):
        p=self.path/'BEST_VALIDATION.json'
        return json.loads(p.read_text()) if p.is_file() else None
    def on_evaluate(self,args,state,control,metrics=None,**kw):
        if metrics is None or 'eval_loss' not in metrics:return
        loss=float(metrics['eval_loss'])
        if not math.isfinite(loss):raise ValueError('nonfinite validation loss')
        temp=[None]
        if state.is_world_process_zero:
            current=self.current()
            if current is None or loss<current['eval_loss']:
                temp[0]=tempfile.mkdtemp(prefix='.best-tmp-',dir=self.dest)
        torch.distributed.broadcast_object_list(temp,src=0)
        if temp[0] is None:return
        p=Path(temp[0])
        # FSDP state gathering is collective, even though only rank zero writes.
        self.trainer.save_model(str(p),_internal_call=True)
        self.trainer.accelerator.wait_for_everyone()
        if state.is_world_process_zero:
            assert len(list(p.glob('*.safetensors')))>0
            (p/'training_args.bin').unlink(missing_ok=True)
            atom(p/'BEST_VALIDATION.json',dict(step=state.global_step,eval_loss=loss,optimizer_saved=False))
            final=self.dest/f'best_val_step_{state.global_step:04d}_{p.name.split("-")[-1]}'
            temp_link=self.dest/f'.{final.name}.link'
            p.rename(final)
            temp_link.symlink_to(final.name);temp_link.replace(self.path)
            for other in self.dest.glob('best_val_step_*'):
                if other!=final and not other.is_symlink():shutil.rmtree(other)
        self.trainer.accelerator.wait_for_everyone()
