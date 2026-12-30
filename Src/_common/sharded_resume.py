"""Keep one HF weight export and rank-local AdamW shards for very large FSDP runs."""
import json
from pathlib import Path

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig,AutoModelForCausalLM

from checkpoints import SuiteTrainer

def restore_weights_before_wrapping(path,rank):
    if rank==0:
        model=AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True,local_files_only=True,torch_dtype=torch.float32)
    else:
        cfg=AutoConfig.from_pretrained(path,trust_remote_code=True,local_files_only=True)
        with init_empty_weights(include_buffers=False):
            model=AutoModelForCausalLM.from_config(cfg,trust_remote_code=True,torch_dtype=torch.float32)
        model.tie_weights()
    if model.config.model_type=='huginn_raven' and getattr(model.config,'untied_depth',False):
        # expand_layers registered the independent cores before the independent adapters.
        # Restore that traversal order before FSDP builds its original parameter shards.
        body=model.transformer
        adapters=body.pop('extra_adapters')
        body['extra_adapters']=adapters
        assert list(body.keys())[-2:]==['extra_cores','extra_adapters']
    return model

class LocalOptimizerTrainer(SuiteTrainer):
    preloaded_checkpoint=None
    compact_best_optimizer=False

    def _save_checkpoint(self,model,trial):
        super()._save_checkpoint(model,trial)
        if not self.compact_best_optimizer:
            return
        best=self.state.best_model_checkpoint
        if self.is_world_process_zero() and best is not None:
            from compact_optimizer import retire_previous_optimizer
            latest=Path(self._get_output_dir(trial=trial))/f'checkpoint-{self.state.global_step}'
            retire_previous_optimizer(Path(best),latest,self.args.world_size)
        self.accelerator.wait_for_everyone()

    def _optimizer_layout(self):
        names={id(param):name for name,param in self.model_wrapped.named_parameters()}
        return [[(names[id(param)],tuple(param.shape)) for param in g['params']] for g in self.optimizer.param_groups]

    def _save_optimizer_and_scheduler(self,output_dir):
        assert self.is_fsdp_enabled and self.accelerator.state.fsdp_plugin.use_orig_params
        path=Path(output_dir)
        path.mkdir(parents=True,exist_ok=True)
        rank=self.args.process_index
        file=path/f'optimizer-rank-{rank:03d}.pt'
        tmp=file.with_suffix('.writing')
        torch.save(dict(rank=rank,world=self.args.world_size,step=self.state.global_step,
            layout=self._optimizer_layout(),optimizer=self.optimizer.state_dict()),tmp)
        tmp.replace(file)
        if self.is_world_process_zero():
            torch.save(self.lr_scheduler.state_dict(),path/'scheduler.pt')
        self.accelerator.wait_for_everyone()
        if self.is_world_process_zero():
            assert all((path/f'optimizer-rank-{i:03d}.pt').is_file() for i in range(self.args.world_size))
            (path/'local_optimizer.json').write_text(json.dumps(dict(step=self.state.global_step,world=self.args.world_size)))

    def _load_from_checkpoint(self,resume_from_checkpoint,model=None):
        path=Path(resume_from_checkpoint).resolve()
        if (path/'optimizer_archived.json').exists():
            raise ValueError(f'Best model weights are retained at {path}. Resume from the latest complete checkpoint.')
        if not (path/'local_optimizer.json').is_file():return super()._load_from_checkpoint(resume_from_checkpoint,model)
        assert path==self.preloaded_checkpoint and self.is_fsdp_enabled
        # The HF export was loaded on rank zero before FSDP synchronized and sharded the model.

    def _load_optimizer_and_scheduler(self,checkpoint):
        if not checkpoint or not (Path(checkpoint)/'local_optimizer.json').is_file():
            return super()._load_optimizer_and_scheduler(checkpoint)
        path=Path(checkpoint);rank=self.args.process_index
        meta=json.loads((path/'local_optimizer.json').read_text())
        assert meta['world']==self.args.world_size and self.preloaded_checkpoint==path.resolve()
        sd=torch.load(path/f'optimizer-rank-{rank:03d}.pt',map_location='cpu',weights_only=True)
        assert sd['world']==meta['world'] and sd['step']==meta['step'] and sd['rank']==rank
        assert sd['layout']==self._optimizer_layout(),'FSDP parameter partition changed'
        self.optimizer.load_state_dict(sd['optimizer'])
        self.lr_scheduler.load_state_dict(torch.load(path/'scheduler.pt',map_location='cpu',weights_only=True))
