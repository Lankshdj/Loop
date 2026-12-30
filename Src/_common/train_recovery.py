import argparse
import json
import math
import os
import sys
import time
from statistics import median
import heapq
from pathlib import Path

os.environ.setdefault('HF_MODULES_CACHE', f"/tmp/ot3-hf-{os.environ.get('RANK','0')}")

import pyarrow as pa
import torch
from torch.utils.data import Dataset, Sampler, Subset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, TrainerCallback, TrainingArguments, set_seed

from layout import SFT, checkpoint_run, DATA, MODELS, NAMES, RUNS, atom
MAX_LENGTH = 32768
from packed_attention_recovery import collate_packed, install_packed_sdpa
from packed_long_layout import install_long_ce
PEAK_LR = SFT["peak_lr"]
MIN_LR_RATE = SFT["min_lr_rate"]

data_root = DATA / '801/ouro'
from checkpoints import SuiteTrainer, committed_checkpoint, committed_paths

class Rows(Dataset):
    def __init__(self, tag, source):
        self.data = pa.ipc.open_file(pa.memory_map(str(source/f'{tag}.arrow'))).read_all()
        self.lengths = self.data.column('length').to_numpy()
        self.ids = self.data.column('input_ids')
        self.prompt = self.data.column('prompt_tokens')
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        return {'input_ids':self.ids[index].as_py(),'prompt_tokens':self.prompt[index].as_py()}

class PaddedTail(Dataset):
    """Pad a partial update without adding supervised tokens."""
    def __init__(self, data, update_size):
        self.data=data
        self.lengths=data.lengths.tolist()
        self.extra=(-len(data)) % update_size
        self.lengths.extend([2]*self.extra)
    def __len__(self):
        return len(self.data)+self.extra
    def __getitem__(self,index):
        if index<len(self.data):
            return self.data[index]
        return {'input_ids':[1,2],'prompt_tokens':1,'dummy':True}

class UpdateOrder(Sampler):
    def __init__(self, data, update_size, micro, layout):
        self.data=data
        self.micro=micro
        self.layout=layout
        self.update_size=update_size
        self.epoch=0
        self.true_size=len(data.data) if isinstance(data,PaddedTail) else len(data)
        self.lengths=data.lengths if isinstance(data,PaddedTail) else [int(data.dataset.lengths[i]) for i in data.indices]
    def __len__(self):
        return len(self.data)
    def set_epoch(self, epoch):
        self.epoch=epoch
    def ordered_indices(self):
        rng=torch.Generator().manual_seed(42+self.epoch)
        selected=torch.randperm(self.true_size,generator=rng).tolist()
        selected.extend(range(self.true_size,len(self.data)))
        for i in range(0,len(selected),self.update_size):
            update=selected[i:i+self.update_size]
            ordered=sorted(update,key=self.lengths.__getitem__,reverse=True)
            if self.layout=='grouped':
                yield from ordered
                continue
            assert self.layout=='balanced' and len(update)%self.micro==0
            slots=[[] for _ in range(len(update)//self.micro)]
            pending=[(0,i) for i in range(len(slots))]
            heapq.heapify(pending)
            for index in ordered:
                cost,slot=heapq.heappop(pending)
                slots[slot].append(index)
                if len(slots[slot])<self.micro:
                    n=self.lengths[index]
                    heapq.heappush(pending,(cost+n+n*n//8192,slot))
            for slot in slots:
                yield from slot
    def __iter__(self):
        return self.ordered_indices()

class FinalExitTrainer(SuiteTrainer):
    def _get_train_sampler(self,train_dataset=None):
        data=train_dataset if train_dataset is not None else self.train_dataset
        return UpdateOrder(data,self.update_size,self.args.per_device_train_batch_size,self.layout)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels=inputs['labels']

        positions=inputs['logit_positions']
        target=labels.index_select(1,positions+1).flatten()
        output=model(input_ids=inputs['input_ids'],packed_targets=target,
                     position_ids=inputs['position_ids'],
                     attention_mask={'full_attention': None},
                     packed_cu_seqlens=inputs['packed_cu_seqlens'],
                     packed_lengths=inputs['packed_lengths'],
                     logits_to_keep=positions,exit_at_step=3,
                     use_weighted_exit=False,use_cache=False)
        ce_sum=output["loss"]
        if num_items_in_batch is None:
            loss=ce_sum / target.ne(-100).sum().clamp_min(1)
        else:
            # Each rank contributes its sum of response-token CE. Trainer counts target
            # tokens across all ranks and all micro-batches in the current update.
            loss=ce_sum * self.args.world_size / num_items_in_batch
        return (loss,output) if return_outputs else loss

class Audit(TrainerCallback):
    def __init__(self,dest,pilot,smoke,confirm_first_eval=False):
        self.dest=dest
        self.pilot=pilot
        self.smoke=smoke
        self.confirm_first_eval=confirm_first_eval
        self.timings=[]
    def on_train_begin(self,args,state,control,model=None,**_):
        if self.smoke:
            self.before=model.model.layers[0].self_attn.q_proj.weight.detach().flatten()[:1024].clone()
    def on_step_begin(self,args,state,control,**_):
        self.step_start=time.time()
        self.last=time.monotonic()
    def on_step_end(self,args,state,control,model=None,**_):
        now=time.monotonic()
        row=dict(step=state.global_step,step_wall_seconds=now-self.last,step_started_utc=self.step_start)
        self.timings.append(row)
        if state.is_world_process_zero:
            self.write(row)
            if self.smoke:
                after=model.model.layers[0].self_attn.q_proj.weight.detach().flatten()[:1024]
                delta=(after-self.before).abs().max().item()
                assert delta>0 and math.isfinite(delta),delta
                atom(self.dest/'UPDATE_CHECK.json',{'max_sampled_weight_delta':delta,'R':4})
        if ((not self.pilot and state.global_step==state.max_steps)
                or (self.confirm_first_eval and state.global_step==1)):
            control.should_evaluate=True
        if not self.pilot and state.global_step==state.max_steps:
            control.should_save=True
        return control
    def on_log(self,args,state,control,logs=None,**_):
        if state.is_world_process_zero:
            self.write(dict(step=state.global_step,**(logs or {})))
    def write(self,row):
        for k,v in row.items():
            assert not isinstance(v,float) or math.isfinite(v),(k,v)
        with (self.dest/'metrics.jsonl').open('a') as file:
            file.write(json.dumps(dict(utc=time.time(),**row))+'\n')

@torch.no_grad()
def audit_kernel(network,device):
    network.eval()
    rows=[dict(input_ids=[184, 394, 511, 621, 2],prompt_tokens=2),
          dict(input_ids=[491, 519, 981, 182, 758, 2],prompt_tokens=2)]
    def forward(items):
        item=collate_packed(items)
        item.pop('labels')
        positions=item.pop('logit_positions')
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            out=network(**{k:v.to(device) if torch.is_tensor(v) else v for k,v in item.items()},
                        attention_mask={'full_attention':None}, logits_to_keep=positions.to(device),
                        use_cache=False, exit_at_step=3, use_weighted_exit=False)
        return out.logits[0].float()
    a=forward(rows)
    b=torch.cat([forward([row]) for row in rows])
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    err=(a-b).abs().mean().item()
    assert err<0.08,err
    rows[0]['input_ids']=[734, 784, 111, 423, 2]
    c=forward(rows)
    cross=(a[-4:]-c[-4:]).abs().max().item()
    assert cross<0.003,cross
    network.train()
    if int(os.environ['RANK'])==0:
        print(f'Packed R4 smoke logits mean_abs_diff={err:.6f} cross_sample_max={cross:.6f}',flush=True)


def install_mlp_chunking(network, limit):
    from torch.utils.checkpoint import checkpoint

    for layer in network.model.layers:
        block=layer.mlp
        def chunked(hidden_states,old=block.forward):
            if hidden_states.shape[1]<=limit:
                return old(hidden_states)
            if torch.is_grad_enabled():
                return torch.cat([checkpoint(old,x,use_reentrant=False,preserve_rng_state=False)
                                  for x in hidden_states.split(limit,dim=1)],dim=1)
            return torch.cat([old(x) for x in hidden_states.split(limit,dim=1)],dim=1)
        block.forward=chunked


class RecoveryTrainer(FinalExitTrainer):
    use_bucket_view=False

    def _load_optimizer_and_scheduler(self, checkpoint):
        super()._load_optimizer_and_scheduler(checkpoint)
        if checkpoint is None:
            return
        # On a legacy cosine checkpoint the optimizer and scheduler reload
        # the old LR. Recalculate it at the restored scheduler position using
        # the new schedule, before the first resumed optimizer update.
        assert self.args.lr_scheduler_type.value=='cosine_with_min_lr'
        scheduler=self.lr_scheduler
        assert isinstance(scheduler,torch.optim.lr_scheduler.LambdaLR)
        assert len(scheduler.base_lrs)==len(self.optimizer.param_groups)==len(scheduler.lr_lambdas)
        rates=[base*factor(scheduler.last_epoch) for base,factor in zip(scheduler.base_lrs,scheduler.lr_lambdas)]
        for group,rate in zip(self.optimizer.param_groups,rates):
            if torch.is_tensor(group['lr']):
                group['lr'].fill_(rate)
            else:
                group['lr']=rate
        scheduler._last_lr=[group['lr'] for group in self.optimizer.param_groups]

    def _wrap_model(self, model, training=True, dataloader=None):
        out=super()._wrap_model(model,training=training,dataloader=dataloader)
        if training and self.use_bucket_view:
            handler=self.accelerator.ddp_handler
            if handler is not None:
                handler.gradient_as_bucket_view=True
        return out


def main(tag,phase,micro,backend):
    model=MODELS/NAMES[tag]/'base'
    layout=os.environ.get('GAIR_LAYOUT','balanced')
    workers=int(os.environ.get('GAIR_WORKERS','2'))
    ffn_chunk=int(os.environ.get('GAIR_FFN_CHUNK','0'))
    assert ffn_chunk in (0,4096,8192,16384)
    recompute=os.environ.get('GAIR_RECOMPUTE','group4')
    variant=os.environ.get('GAIR_VARIANT',f'{backend}-mb{micro}')
    assert layout in ('balanced','grouped') and recompute in ('group2','group4','group8','full','none') and workers in (2,4,8)
    smoke=phase=='smoke'
    pilot=phase!='full'
    confirm_first_eval=tag=='o26' and phase=='confirm' and micro==1
    world=int(os.environ['WORLD_SIZE'])
    assert world=={'o14':16,'o26':32}[tag]
    global_batch=128
    assert global_batch%(micro*world)==0
    accumulate=global_batch//(world*micro)
    run=RUNS/NAMES[tag]/'shared'
    dest=run/'full' if not pilot else run/phase/variant
    dest.mkdir(exist_ok=True,parents=True)
    weights = checkpoint_run(dest)
    weights.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    torch.set_num_threads(3)
    source=(data_root/'smoke-data' if pilot else data_root)
    data=json.loads((data_root/'DATA_COMPLETE.json').read_text())
    assert data['cutoff_len']==MAX_LENGTH and data['minimum_total_tokens_exclusive']==16384
    assert data['question_disjoint'] and data['prompt_sha256']
    train,validation=Rows('train',source),Rows('validation',source)
    actual_rows=data['splits']['train']['rows']
    assert (len(train),len(validation))==((512,48) if pilot else (actual_rows,data['splits']['validation']['rows']))
    total_steps=math.ceil(actual_rows/128)*5
    if pilot:
        if smoke:
            largest=sorted(range(len(train)),key=lambda i:int(train.lengths[i]),reverse=True)[:16]
            held=set(largest)
            trial=largest+[i for i in range(len(train)) if i not in held][:global_batch-len(largest)]
        else:
            trial=list(range(4*global_batch))
        train=Subset(train,trial)
        if smoke or confirm_first_eval:
            validation=Subset(validation,list(range(world)))
    else:
        train=PaddedTail(train,global_batch)
    if pilot and not smoke:
        pilot_order=UpdateOrder(train,global_batch,micro,layout)
        indices=list(pilot_order)
        step_tokens=[sum(pilot_order.lengths[i] for i in indices[start:start+global_batch])
                     for start in range(0,len(indices),global_batch)]
        step_packed_tokens=step_tokens[:]
    tok=AutoTokenizer.from_pretrained(model,trust_remote_code=True,local_files_only=True)
    tok.pad_token=tok.eos_token;tok.padding_side='right'
    cfg=AutoConfig.from_pretrained(model,trust_remote_code=True,local_files_only=True)
    assert cfg.total_ut_steps==4
    cfg.use_cache=False
    network=AutoModelForCausalLM.from_pretrained(model,config=cfg,trust_remote_code=True,local_files_only=True,
              torch_dtype=torch.float32,attn_implementation='sdpa')
    assert network.model.total_ut_steps==4 and not network.model.has_sliding_layers
    install_packed_sdpa(backend)
    install_long_ce(network,group_size={'group2':2,'group4':4,'group8':8}.get(recompute,0),loss_chunk_tokens=1024)
    if ffn_chunk:
        install_mlp_chunking(network, ffn_chunk)
    for p in network.model.early_exit_gate.parameters():
        p.requires_grad_(False)
    args=TrainingArguments(
        output_dir=str(weights/'checkpoints'),num_train_epochs=5,max_steps=(1 if smoke else 4) if pilot else -1,
        per_device_train_batch_size=micro,per_device_eval_batch_size=1,gradient_accumulation_steps=accumulate,
        # With the real schedule the first update uses LR=0. The smoke
        # instead tests a nonzero update at the first nonzero warmup LR.
        learning_rate=PEAK_LR*MIN_LR_RATE if smoke else PEAK_LR,warmup_steps=0 if smoke else SFT["warmup_steps"],
        lr_scheduler_type='constant' if smoke else 'cosine_with_min_lr',
        lr_scheduler_kwargs={} if smoke else {'min_lr_rate':MIN_LR_RATE},
        weight_decay=0.,optim='adamw_torch_fused',adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-8,
        max_grad_norm=1.,bf16=True,tf32=True,gradient_checkpointing=recompute=='full',
        gradient_checkpointing_kwargs={'use_reentrant':False},ddp_find_unused_parameters=False,
        average_tokens_across_devices=True,eval_strategy='no' if pilot and not smoke else 'steps',eval_steps=1 if smoke else SFT["eval_steps"],
        save_strategy='no' if pilot else 'steps',save_steps=SFT["save_steps"],save_total_limit=1,save_only_model=False,
        logging_steps=1,report_to=[],dataloader_num_workers=workers,
        dataloader_persistent_workers=True,seed=42,data_seed=42,remove_unused_columns=False,
        prediction_loss_only=True,label_names=['labels'],disable_tqdm=True,
        accelerator_config={'use_seedable_sampler':False})
    assert args.world_size==world
    audit=Audit(dest,pilot,smoke,confirm_first_eval)
    trainer=RecoveryTrainer(model=network,args=args,train_dataset=train,eval_dataset=validation,
                             data_collator=collate_packed,processing_class=tok,callbacks=[audit])
    if smoke:
        audit_kernel(trainer.model,args.device)
    trainer.model_accepts_loss_kwargs=True
    trainer.use_bucket_view=tag=='o26'
    trainer.update_size=global_batch
    trainer.layout=layout
    resume=None if pilot else committed_checkpoint(weights/'checkpoints', world, sharded_optimizer=False)
    if trainer.is_world_process_zero():
        atom(dest/'SETTINGS.json',dict(R=4,train_rows=len(train) if pilot else actual_rows,validation_rows=len(validation),
             global_batch=global_batch,micro_batch=micro,gradient_accumulation=accumulate,world_size=world,
             model=str(model),planned_full_steps=total_steps,max_length=MAX_LENGTH,packing=True,packing_backend=backend,variant=variant,layout=layout,recompute=recompute,workers=workers,ffn_chunk=ffn_chunk,tail_dummy_rows=0 if pilot else train.extra,
             loss='token-mean response-only CE at R4',ce_chunk_tokens=1024,resume=resume,
             schedule_min_lr=None if smoke else PEAK_LR*MIN_LR_RATE,
             training_arguments=args.to_dict()))
    result=trainer.train(resume_from_checkpoint=resume)
    peak=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=args.device)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(peak,op=torch.distributed.ReduceOp.MAX)
    if trainer.is_world_process_zero():
        step=trainer.state.global_step
        assert step==((1 if smoke else 4) if pilot else total_steps) and math.isfinite(result.training_loss)
        record=dict(step=step,train=result.metrics,micro_batch=micro,gradient_accumulation=accumulate,
                    global_batch=global_batch,gpus=world,gpu=torch.cuda.get_device_name(),
                    peak_gpu_gib=peak[0].item()/2**30,reserved_gpu_gib=peak[1].item()/2**30,
                    gpu_capacity_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                    packing=True,packing_backend=backend,variant=variant,layout=layout,recompute=recompute,workers=workers,ffn_chunk=ffn_chunk,optimizer_saved=not pilot)
        if smoke:
            evaluation=[d for d in trainer.state.log_history if d.get('step')==step and 'eval_loss' in d]
            assert len(evaluation)==1 and math.isfinite(evaluation[0]['eval_loss'])
            assert (dest/'UPDATE_CHECK.json').is_file()
            record.update(validation=evaluation[0])
        elif pilot:
            if confirm_first_eval:
                ev=[d for d in trainer.state.log_history if d.get('step')==1 and 'eval_loss' in d]
                assert len(ev)==1 and math.isfinite(ev[0]['eval_loss'])
                record['validation_at_step_1']=ev[0]
            seconds=[x['step_wall_seconds'] for x in audit.timings]
            record.update(step_seconds=seconds,step_real_tokens=step_tokens,step_packed_tokens=step_packed_tokens,
                median_step_seconds=median(seconds[1:]),
                aggregate_real_tokens_per_second=sum(step_tokens[1:])/sum(seconds[1:]),
                padding_fraction=0.0)
        else:
            evaluation=[d for d in trainer.state.log_history if d.get('step')==step and 'eval_loss' in d]
            assert len(evaluation)==1 and math.isfinite(evaluation[0]['eval_loss'])
            checkpoints=committed_paths(weights/'checkpoints')
            assert len(checkpoints)==1 and checkpoints[0].endswith(f'checkpoint-{step}')
            ckpt=Path(checkpoints[0])
            assert all((ckpt/n).is_file() for n in ('optimizer.pt','scheduler.pt','config.json','tokenizer.json'))
            assert len(list(ckpt.glob('rng_state_*.pth')))==args.world_size
            record.update(validation=evaluation[0],checkpoint=str(ckpt))
        atom(dest/'COMPLETE.json',record)
    trainer.accelerator.wait_for_everyone()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('tag',choices=('o14','o26'))
    parser.add_argument('phase',choices=('smoke','confirm','full'))
    parser.add_argument('micro',type=int,choices=(1,2,4,8))
    parser.add_argument('backend',choices=('native_varlen','segmented_sdpa'))
    options=parser.parse_args()
    main(options.tag,options.phase,options.micro,options.backend)
