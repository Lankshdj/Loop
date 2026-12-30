"""Same GAIR 801 packed SFT as shared R4, with an independent copy per pass."""
import argparse
import json,math,os,time
from pathlib import Path
from statistics import median
from functools import partial
from types import MethodType

os.environ['HF_MODULES_CACHE']=f"/tmp/801-u14-hf-{os.environ.get('RANK','0')}"
import torch
from torch.utils.data import Subset
from torch.utils.checkpoint import checkpoint
from torch.nn.functional import cross_entropy,linear
from torch.distributed.fsdp import MixedPrecision
from transformers import AutoTokenizer,TrainingArguments,TrainerCallback,set_seed

from train_recovery import Rows,PaddedTail,UpdateOrder,FinalExitTrainer,install_mlp_chunking
from packed_attention_recovery import install_packed_sdpa,collate_packed
from layout import SFT, checkpoint_run, atom, MODELS, DATA, RUNS
from checkpoints import committed_checkpoint,committed_paths
from sharded_resume import LocalOptimizerTrainer,restore_weights_before_wrapping
from fsdp_accumulation import keep_gradients_sharded

data_root=DATA/'801/ouro'
run=RUNS/'Ouro-1.4B-Base/expanded-norm'
initial=MODELS/'Ouro-1.4B-Base/expanded-norm-init'
total=525


def install_untied_ce(network,group_size):
    dec=network.model
    assert len(dec.layers)==96 and dec.config.num_hidden_layers==24 and dec.total_ut_steps==4
    plain=network.forward
    def ce(h,w,t):
        return cross_entropy(linear(h,w).float(),t,ignore_index=-100,reduction='sum')
    def forward(self,*args,packed_targets=None,**kw):
        if packed_targets is None:return plain(*args,**kw)
        assert not args and kw.pop('exit_at_step')==3 and not kw.pop('use_weighted_exit') and not kw.pop('use_cache')
        assert kw.pop('attention_mask')=={'full_attention':None}
        ids=kw.pop('input_ids');positions=kw.pop('logits_to_keep')
        pos=kw.pop('position_ids');cu=kw.pop('packed_cu_seqlens');lengths=kw.pop('packed_lengths')
        assert not kw
        h=dec.embed_tokens(ids)
        cache_pos=torch.arange(ids.shape[1],device=h.device)
        rope=dec.rotary_emb(h,pos)
        def block(h,*,layers,loop):
            for layer in layers:
                h=layer(h,attention_mask=None,position_ids=pos,use_cache=False,cache_position=cache_pos,
                        position_embeddings=rope,past_key_value=None,current_ut=loop,
                        packed_cu_seqlens=cu,packed_lengths=lengths)
            return h
        for loop in range(4):
            # Each pass uses its physical decoder layers and its own exit norm.
            for first in range(loop*24,(loop+1)*24,group_size):
                body=partial(block,layers=tuple(dec.layers[first:first+group_size]),loop=loop)
                h=checkpoint(body,h,use_reentrant=False,preserve_rng_state=False) if self.training and torch.is_grad_enabled() else body(h)
            h=(dec.loop_norms[loop] if loop<3 else dec.norm)(h)
        h=h.index_select(1,positions).flatten(0,1)
        assert len(h)==packed_targets.numel()
        loss=[]
        for x,y in zip(h.split(1024),packed_targets.split(1024)):
            loss.append(checkpoint(ce,x,self.lm_head.weight,y,use_reentrant=False,preserve_rng_state=False)
                       if self.training and torch.is_grad_enabled() else ce(x,self.lm_head.weight,y))
        return {'loss':torch.stack(loss).sum()}
    network.forward=MethodType(forward,network)


class UntiedTrainer(LocalOptimizerTrainer):
    _get_train_sampler=FinalExitTrainer._get_train_sampler
    compute_loss=FinalExitTrainer.compute_loss


class Track(TrainerCallback):
    def __init__(self,dest,phase,trainer):
        self.dest,self.phase,self.trainer=dest,phase,trainer
        self.timings=[]
    def on_train_begin(self,args,state,control,**kw):
        if self.phase=='smoke':
            base=self.trainer.accelerator.unwrap_model(self.trainer.model)
            self.params=[base.model.layers[24*i].self_attn.q_proj.weight for i in range(4)]
            self.params.extend(n.weight for n in [*base.model.loop_norms, base.model.norm])
            self.ref=[p.detach().reshape(-1)[:256].clone() for p in self.params]
    def on_step_begin(self,args,state,control,**kw):
        self.start,self.tick=time.time(),time.monotonic()
    def on_step_end(self,args,state,control,**kw):
        self.timings.append(time.monotonic()-self.tick)
        if state.is_world_process_zero:
            self.log(dict(step=state.global_step,step_started_utc=self.start,step_wall_seconds=self.timings[-1]))
        if self.phase=='smoke':
            d=[(p.detach().reshape(-1)[:len(ref)]-ref).abs().max().item() if ref.numel() else 0.
               for p,ref in zip(self.params,self.ref)]
            x=torch.tensor(d,device=args.device)
            torch.distributed.all_reduce(x,op=torch.distributed.ReduceOp.MAX)
            assert torch.isfinite(x).all() and (x>0).all(),x
            if state.is_world_process_zero:atom(self.dest/'UPDATE_CHECK.json',{'per_loop_max_sampled_change':x[:4].tolist(), 'per_exit_norm_change':x[4:].tolist()})
        if self.phase=='smoke' or (self.phase=='full' and state.global_step==state.max_steps):
            control.should_evaluate=True
        if self.phase=='full' and state.global_step==state.max_steps:
            control.should_save=True
        return control
    def log(self,record):
        with (self.dest/'metrics.jsonl').open('a') as f:f.write(json.dumps(dict(utc=time.time(),**record))+'\n')
    def on_log(self,args,state,control,logs=None,**kw):
        if state.is_world_process_zero:
            self.log(dict(step=state.global_step,**(logs or {})))


def main(phase,micro,group,backend,variant,ffn):
    world=int(os.environ['WORLD_SIZE']);assert world==16 and (128%(world*micro))==0
    torch.set_num_threads(3)
    set_seed(42)
    full=phase=='full'
    dest=run/'full' if full else run/phase/variant
    dest.mkdir(parents=True,exist_ok=True)
    weights = checkpoint_run(dest)
    weights.mkdir(parents=True, exist_ok=True)
    proof=json.loads((initial/'INIT_EQUIVALENT.json').read_text())
    assert proof['physical_layers']==96 and proof['loop_norm_shared'] is False and proof['max_abs_probability_difference']==0 and proof['max_abs_logit_difference']==0
    data=json.loads((data_root/'DATA_COMPLETE.json').read_text())
    assert data['cutoff_len']==32768 and data['minimum_total_tokens_exclusive']==16384 and data['question_disjoint']
    dr=(data_root if full else data_root/'smoke-data')
    train,val=Rows('train',dr),Rows('validation',dr)
    if full:
        assert (len(train),len(val))==(13324,656)
        train=PaddedTail(train,128)
    elif phase=='smoke':
        max16=sorted(range(len(train)),key=lambda i:int(train.lengths[i]),reverse=True)[:16]
        seen=set(max16)
        train=Subset(train,(max16+[i for i in range(len(train)) if i not in seen])[:128])
        val=Subset(val,list(range(world)))
    else:
        train=Subset(train,range(512))
    chunks=128//(world*micro)
    smoke=phase=='smoke'
    args=TrainingArguments(output_dir=str(weights/'checkpoints'),num_train_epochs=5,max_steps=-1 if full else 1 if smoke else 4,
        per_device_train_batch_size=micro,per_device_eval_batch_size=1,gradient_accumulation_steps=chunks,
        learning_rate=4e-6 if smoke else SFT["peak_lr"],warmup_steps=0 if smoke else SFT["warmup_steps"],
        lr_scheduler_type='constant' if smoke else 'cosine_with_min_lr',lr_scheduler_kwargs={} if smoke else {'min_lr_rate':SFT['min_lr_rate']},
        weight_decay=0.,optim='adamw_torch_fused',adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-8,max_grad_norm=1.,
        bf16=True,tf32=True,fsdp='full_shard auto_wrap',
        fsdp_config={'transformer_layer_cls_to_wrap':['OuroDecoderLayer'],'use_orig_params':True,
                     'cpu_ram_efficient_loading':True,'sync_module_states':True},
        accelerator_config={'use_seedable_sampler':False,'gradient_accumulation_kwargs':{'sync_each_batch':True}},
        average_tokens_across_devices=True,gradient_checkpointing=False,ddp_find_unused_parameters=False,
        eval_strategy='steps' if full else 'no',eval_steps=SFT["eval_steps"],
        save_strategy='steps' if full else 'no',save_steps=SFT["save_steps"],save_total_limit=1,save_only_model=False,
        logging_steps=1,report_to=[],dataloader_num_workers=2,dataloader_persistent_workers=True,
        seed=42,data_seed=42,remove_unused_columns=False,prediction_loss_only=True,label_names=['labels'],disable_tqdm=True)
    device=args.device
    assert args.world_size==world
    resume=committed_checkpoint(weights/'checkpoints', world, sharded_optimizer=True) if full else None
    network=restore_weights_before_wrapping(resume or initial,args.process_index)
    network.config.use_cache=False
    network.config._attn_implementation='sdpa'
    assert len(network.model.layers)==96 and network.model.total_ut_steps==4
    layerweights=[network.model.layers[i*24].self_attn.q_proj.weight for i in range(4)]
    assert len(set(map(id,layerweights)))==4
    if args.process_index==0:assert len({p.data_ptr() for p in layerweights})==4
    norm_params = [m.weight for m in [*network.model.loop_norms, network.model.norm]]
    assert len(norm_params)==4 and len(set(map(id,norm_params)))==4
    if args.process_index==0: assert len({p.data_ptr() for p in norm_params})==4
    for p in network.model.early_exit_gate.parameters():p.requires_grad_(False)
    install_packed_sdpa(backend)
    install_untied_ce(network,group)
    if ffn:install_mlp_chunking(network,ffn)
    tok=AutoTokenizer.from_pretrained(MODELS/'Ouro-1.4B-Base/base',trust_remote_code=True,local_files_only=True)
    tok.pad_token=tok.eos_token;tok.padding_side='right'
    trainer=UntiedTrainer(model=network,args=args,train_dataset=train,eval_dataset=val,data_collator=collate_packed,processing_class=tok)
    # Preserve the shared experiment's FP32 parameters/Adam and BF16 autocast ops.
    plug=trainer.accelerator.state.fsdp_plugin
    assert plug.fsdp_version==1 and plug.use_orig_params
    plug.mixed_precision_policy=MixedPrecision(cast_forward_inputs=False,cast_root_forward_inputs=False)
    plug.set_state_dict_type('FULL_STATE_DICT')
    patch=keep_gradients_sharded(trainer.accelerator,sync_each_batch=True)
    trainer.model_accepts_loss_kwargs=True
    trainer.update_size=128;trainer.layout='balanced'
    if resume:
        trainer.preloaded_checkpoint=Path(resume).resolve()
        from resume_epoch import fix_resumed_epoch
        fix_resumed_epoch(trainer)
    track=Track(dest,phase,trainer)
    trainer.add_callback(track)
    if trainer.is_world_process_zero():
        atom(dest/'SETTINGS.json',dict(variant=variant,expanded=True,physical_layers=96,logical_R=4,independent_loop_norms=True,
            parameters=proof['expanded_parameters'],gpus=world,batch=128,micro=micro,accumulation=chunks,
            group=group,ffn=ffn,backend=backend,training_data=str(dr),data_prompt_sha256=data['prompt_sha256'],
            loss='packed response-only final exit token-mean causal CE',parallel='FSDP1 full shard, FP32 parameters + BF16 autocast',resume=resume,
            training_arguments=args.to_dict()))
    result=trainer.train(resume_from_checkpoint=resume)
    p=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=device)
    torch.distributed.all_reduce(p,op=torch.distributed.ReduceOp.MAX)
    if trainer.is_world_process_zero():
        step=trainer.state.global_step
        assert step==(total if full else 1 if smoke else 4) and math.isfinite(result.training_loss)
        vv=[q for q in trainer.state.log_history if q.get('step')==step and 'eval_loss' in q]
        if full or smoke:assert len(vv)==1 and math.isfinite(vv[0]['eval_loss'])
        rec=dict(step=step,validation=vv[0] if vv else None,epoch=trainer.state.epoch,train=result.metrics,
                 gpus=world,batch=128,micro=micro,accumulation=chunks,group=group,ffn=ffn,backend=backend,variant=variant,
                 peak_gpu_gib=p[0].item()/2**30,reserved_gpu_gib=p[1].item()/2**30,
                 capacity_gib=torch.cuda.get_device_properties(0).total_memory/2**30,
                 step_time=track.timings,partial_shard_reductions=patch)
        if smoke:assert (dest/'UPDATE_CHECK.json').is_file()
        if phase=='confirm':
            order=UpdateOrder(train,128,micro,'balanced')
            ii=list(order.ordered_indices())
            totals=[sum(order.lengths[i] for i in ii[j:j+128]) for j in range(0,len(ii),128)]
            rec['tokens_per_second']=sum(totals[1:])/sum(track.timings[1:])
        if full:
            checkpoints=committed_paths(weights/'checkpoints')
            assert len(checkpoints)==1 and checkpoints[0].endswith('checkpoint-525')
            ck=Path(checkpoints[0])
            assert (ck/'config.json').is_file() and any(ck.glob('*.safetensors'))
            assert (ck/'local_optimizer.json').is_file() and (ck/'scheduler.pt').is_file()
            assert all((ck/f'optimizer-rank-{i:03d}.pt').is_file() and (ck/f'rng_state_{i}.pth').is_file() for i in range(world))
            rec.update(checkpoint=str(ck),optimizer_saved=True)
        atom(dest/'COMPLETE.json',rec)
    trainer.accelerator.wait_for_everyone()


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('phase',choices=['smoke','confirm','full'])
    a.add_argument('micro',type=int,choices=[1,2,4])
    a.add_argument('group',type=int,choices=[2,4,8])
    a.add_argument('backend',choices=['segmented_sdpa','native_varlen'])
    a.add_argument('variant')
    a.add_argument('ffn',type=int,choices=[0,2048,4096,8192])
    v=a.parse_args();main(v.phase,v.micro,v.group,v.backend,v.variant,v.ffn)
