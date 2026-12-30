import argparse
from functools import partial
from pathlib import Path
from statistics import median
from types import MethodType
import json, math, os, sys, time

import torch
from torch.nn.functional import cross_entropy, linear, scaled_dot_product_attention as sdpa
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Subset
from torch.distributed.fsdp import MixedPrecision
from transformers import AutoTokenizer, TrainerCallback, TrainingArguments, set_seed

from layout import SFT, checkpoint_run, DATA, MODELS, NAMES, RUNS
RUN=DATA/"801/nb"
from train_recovery import Rows, PaddedTail, UpdateOrder, install_mlp_chunking
from packed_attention_recovery import collate_packed
from sharded_resume import LocalOptimizerTrainer, restore_weights_before_wrapping
from checkpoints import committed_checkpoint, committed_paths
from fsdp_accumulation import keep_gradients_sharded

OLD_SHARED=MODELS/NAMES["nb"]/"base"
OLD_EXPANDED=MODELS/NAMES["nb"]/"expanded-init"

def atom(p, out):
    p.parent.mkdir(exist_ok=True, parents=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(out,default=str,indent=2)+"\n")
    t.replace(p)

def install_packed(network, backend):
    assert network.model.ngram_embeddings is None
    assert not network.config.attention_dropout and not getattr(network.config,"enable_depth_attention",False)
    assert not getattr(network.config,"loop_share_kv",False)
    assert not getattr(network.config,"enable_hyper_connection",False)
    layer_type = type(network.model.layers[0].self_attn)
    native_function = layer_type.forward
    rotary = native_function.__globals__["apply_rotary_pos_emb"]

    def packed_attn(self, hidden_states, attention_mask=None, position_ids=None,
                    past_key_value=None, output_attentions=False, use_cache=False,
                    cache_position=None, **kwargs):
        if not isinstance(attention_mask, dict) or "packed_lengths" not in attention_mask:
            return native_function(self, hidden_states, attention_mask,position_ids,
                                   past_key_value,output_attentions,use_cache,cache_position,**kwargs)
        lengths=attention_mask["packed_lengths"]
        b,t,_=hidden_states.shape
        assert b==1 and t==sum(lengths) and not use_cache and past_key_value is None and not output_attentions
        assert all(kwargs.get(k) is None for k in ("loop_share_kv_cache","depth_attention_kv_cache"))
        def mk(proj,heads):
            return proj(hidden_states).view(b,t,heads,self.head_dim).transpose(1,2)
        q=mk(self.q_proj,self.num_heads)
        k=mk(self.k_proj,self.num_key_value_heads)
        v=mk(self.v_proj,self.num_key_value_heads)
        if self.q_layernorm is not None: q=self.q_layernorm(q)
        if self.k_layernorm is not None: k=self.k_layernorm(k)
        cos,sin=self.rotary_emb(v,position_ids)
        q,k=rotary(q,k,cos,sin)
        q,k,v=(x.to(torch.bfloat16) for x in (q,k,v))
        if backend=="varlen" and len(lengths)>1:
            from torch.nn.attention.varlen import varlen_attn
            cu=attention_mask["packed_cu_seqlens"]
            a,bk,c=(x.squeeze(0).transpose(0,1).contiguous() for x in (q,k,v))
            result=varlen_attn(a,bk,c,cu,cu,max(lengths),max(lengths),
                               window_size=(-1,0),enable_gqa=True)
            result=result.reshape(1,t,self.num_heads*self.head_dim)
        else:
            # SDPA flash with native GQA, segment boundaries are always independent.
            pieces=(x.split(lengths,dim=-2) for x in (q,k,v))
            result=torch.cat([sdpa(a,bk,c,is_causal=True,enable_gqa=True) for a,bk,c in zip(*pieces)],dim=-2)
            result=result.transpose(1,2).reshape(1,t,self.num_heads*self.head_dim)
        return self.o_proj(result),None,None

    layer_type.forward=packed_attn
    original_mask=network.model._update_causal_mask
    def no_dense_mask(self, attention_mask, *args, **kwargs):
        # The decoder passes this argument to checkpoint and replays it on backward.
        if isinstance(attention_mask, dict) and "packed_lengths" in attention_mask:
            return attention_mask
        return original_mask(attention_mask, *args, **kwargs)
    network.model._update_causal_mask=MethodType(no_dense_mask,network.model)
    original_lm=network.forward

    def ce(h,w,target):
        return cross_entropy(linear(h,w).float(),target,reduction="sum",ignore_index=-100)
    def new_forward(self,*a,positions=None,packed_targets=None,**kwargs):
        if packed_targets is None:return original_lm(*a,**kwargs)
        assert "packed_lengths" in kwargs["attention_mask"] and not a
        h=self.model(**kwargs).last_hidden_state.index_select(1,positions).squeeze(0)
        losses=[]
        for u,v in zip(h.split(1024),packed_targets.split(1024)):
            losses.append(checkpoint(ce,u,self.lm_head.weight,v,use_reentrant=False,preserve_rng_state=False)
                          if torch.is_grad_enabled() else ce(u,self.lm_head.weight,v))
        return {"loss":torch.stack(losses).sum()}
    network.forward=MethodType(new_forward,network)

class PackedTrainer(LocalOptimizerTrainer):
    def _get_train_sampler(self,train_dataset=None):
        data=self.train_dataset if train_dataset is None else train_dataset
        return UpdateOrder(data,128,self.args.per_device_train_batch_size,"balanced")
    def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
        labels=inputs["labels"]
        positions=inputs["logit_positions"]
        target=labels.index_select(1,positions+1).flatten()
        mask = {"packed_lengths": tuple(inputs["packed_lengths"]),
                "packed_cu_seqlens": inputs["packed_cu_seqlens"]}
        out=model(input_ids=inputs["input_ids"],position_ids=inputs["position_ids"],attention_mask=mask,
                  positions=positions,packed_targets=target,use_cache=False,output_attentions=False,return_dict=True)
        denom=target.ne(-100).sum().clamp_min(1) if num_items_in_batch is None else num_items_in_batch
        loss=out["loss"]*(1 if num_items_in_batch is None else self.args.world_size)/denom
        return (loss,out) if return_outputs else loss

class Track(TrainerCallback):
    def __init__(self, out, phase, final):
        self.out=out; self.phase=phase; self.final=final; self.times=[]
    def on_step_begin(self,args,state,control,**kw):self.start=time.monotonic()
    def on_step_end(self,args,state,control,**kw):
        self.times.append(time.monotonic()-self.start)
        if state.is_world_process_zero:
            atom(self.out/"PROGRESS.json",dict(step=state.global_step,seconds_last_step=self.times[-1],phase=self.phase))
        if self.phase=="full" and state.global_step==self.final:
            control.should_evaluate=True
            control.should_save=True
        return control
    def on_log(self,args,state,control,logs=None,**kw):
        if state.is_world_process_zero:
            with (self.out/"METRICS.jsonl").open("a") as f:f.write(json.dumps(dict(step=state.global_step,**(logs or {})))+"\n")

def main(which,phase,micro,backend,ffn):
    data=json.loads((RUN/"DATA_COMPLETE.json").read_text())
    variant=f"m{micro}-{backend}-f{ffn}"
    out=RUNS/NAMES["nb"]/which/("full" if phase=="full" else f"{phase}/{variant}")
    out.mkdir(exist_ok=True,parents=True)
    weights = checkpoint_run(out)
    weights.mkdir(parents=True, exist_ok=True)
    world=int(os.environ["WORLD_SIZE"])
    assert world==16 and 128%(world*micro)==0
    set_seed(42); torch.set_num_threads(3)
    train,val=Rows("train",RUN),Rows("validation",RUN)
    rows=len(train); numval=len(val)
    final=data["optimizer_steps"]
    assert final==math.ceil(rows/128)*5
    if phase=="smoke":
        upper=sorted(range(rows),key=lambda i:int(train.lengths[i]),reverse=True)[:16]; held=set(upper)
        train=Subset(train,(upper+[i for i in range(rows) if i not in held])[:128])
        vi=sorted(range(numval),key=lambda i:int(val.lengths[i]),reverse=True)[:16]
        val=Subset(val,vi)
    elif phase=="pilot":train=Subset(train,list(range(384)))
    else:train=PaddedTail(train,128)
    args=TrainingArguments(
        output_dir=str(weights/"checkpoints"),num_train_epochs=5,max_steps={"full":-1,"smoke":1,"pilot":3}[phase],
        per_device_train_batch_size=micro,per_device_eval_batch_size=1,gradient_accumulation_steps=128//(world*micro),
        learning_rate=4e-6 if phase=="smoke" else SFT["peak_lr"],warmup_steps=0 if phase=="smoke" else SFT["warmup_steps"],
        lr_scheduler_type="constant" if phase=="smoke" else "cosine_with_min_lr",
        lr_scheduler_kwargs={} if phase=="smoke" else {"min_lr_rate":SFT["min_lr_rate"]}, weight_decay=0.,
        optim="adamw_torch_fused",adam_beta1=.9,adam_beta2=.999,adam_epsilon=1e-8,max_grad_norm=1.,
        bf16=True,tf32=True,fsdp="full_shard auto_wrap",
        fsdp_config={"transformer_layer_cls_to_wrap":["NanbeigeDecoderLayer"],"use_orig_params":True,
                     "cpu_ram_efficient_loading":True,"sync_module_states":True},
        accelerator_config={"use_seedable_sampler":False,"gradient_accumulation_kwargs":{"sync_each_batch":True}},
        average_tokens_across_devices=True,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},ddp_find_unused_parameters=False,
        eval_strategy="no" if phase=="pilot" else "steps",eval_steps=1 if phase=="smoke" else SFT["eval_steps"],
        save_strategy="steps" if phase=="full" else "no",save_steps=SFT["save_steps"],save_total_limit=1,save_only_model=False,
        logging_steps=1,report_to=[],dataloader_num_workers=2,dataloader_persistent_workers=True,
        seed=42,data_seed=42,remove_unused_columns=False,prediction_loss_only=True,label_names=["labels"],disable_tqdm=True)
    _=args.device
    assert args.world_size==world
    resume=committed_checkpoint(weights/"checkpoints", world, sharded_optimizer=True) if phase=="full" else None
    model=restore_weights_before_wrapping(resume or (OLD_SHARED if which=="shared" else OLD_EXPANDED),args.process_index)
    model.config._attn_implementation="sdpa"
    model.config.use_cache=False
    assert model.config.num_loops==2 and len(model.model.layers)==(22 if which=="shared" else 44)
    if which=="expanded":
        assert len({id(x.self_attn.q_proj.weight) for x in model.model.layers})==44
        assert json.loads((OLD_EXPANDED/"EQUIVALENT.json").read_text())["full"]["logits_exact"]
    assert type(model.model.layers[0].self_attn).__name__=="NanbeigeSdpaAttention",type(model.model.layers[0].self_attn)
    install_packed(model,backend)
    if ffn:install_mlp_chunking(model,ffn)
    tok=AutoTokenizer.from_pretrained(OLD_SHARED,use_fast=False,local_files_only=True)
    trainer=PackedTrainer(model=model,args=args,train_dataset=train,eval_dataset=val,
                          data_collator=collate_packed,processing_class=tok)
    plug=trainer.accelerator.state.fsdp_plugin
    assert plug.fsdp_version==1 and plug.use_orig_params
    plug.mixed_precision_policy=MixedPrecision(cast_forward_inputs=False,cast_root_forward_inputs=False)
    plug.set_state_dict_type("FULL_STATE_DICT")
    keep_gradients_sharded(trainer.accelerator,sync_each_batch=True)
    trainer.model_accepts_loss_kwargs=True
    if resume:
        trainer.preloaded_checkpoint=Path(resume).resolve()
        from resume_epoch import fix_resumed_epoch
        fix_resumed_epoch(trainer)
    monitor=Track(out,phase,final); trainer.add_callback(monitor)
    if trainer.is_world_process_zero():
        atom(out/"SETTINGS.json",dict(variant=variant,which=which,physical_layers=len(model.model.layers),
                                     logical_visits=44,parameters=sum(p.numel() for p in model.parameters()),
                                     rows=rows,validation_rows=numval,planned_steps=final,micro=micro,
                                     accum=args.gradient_accumulation_steps,packing=True,training_arguments=args.to_dict()))
    run=trainer.train(resume_from_checkpoint=resume)
    peak=torch.tensor([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()],device=args.device)
    torch.distributed.all_reduce(peak,op=torch.distributed.ReduceOp.MAX)
    if trainer.is_world_process_zero():
        step=trainer.state.global_step
        assert step=={"full":final,"smoke":1,"pilot":3}[phase] and math.isfinite(run.training_loss)
        v=[r for r in trainer.state.log_history if r.get("step")==step and "eval_loss" in r]
        if phase!="pilot":assert len(v)==1 and math.isfinite(v[0]["eval_loss"])
        rec=dict(phase=phase,step=step,loss=run.training_loss,validation=v[0] if v else None,variant=variant,
                 micro=micro,gpus=world,gradient_accumulation=args.gradient_accumulation_steps,backend=backend,
                 ffn=ffn,median_step_s=median(monitor.times[1:] or monitor.times),
                 peak_allocated_gib=float(peak[0]/2**30),peak_reserved_gib=float(peak[1]/2**30))
        if phase=="pilot":
            ii=list(UpdateOrder(train,128,micro,"balanced").ordered_indices())
            rec["tokens_per_second"]=sum(train.dataset.lengths[train.indices[i]] for i in ii[128:])/sum(monitor.times[1:])
        if phase=="full":
            check=committed_paths(weights/"checkpoints")
            assert len(check)==1 and Path(check[0]).name==f"checkpoint-{final}"
            rec.update(checkpoint=str(check[0]),optimizer_saved=True)
        atom(out/"COMPLETE.json",rec)
    trainer.accelerator.wait_for_everyone()

if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("model",choices=("shared","expanded"));a.add_argument("phase",choices=("smoke","pilot","full"))
    a.add_argument("micro",type=int,choices=(1,2,4));a.add_argument("backend",choices=("sdpa","varlen"))
    a.add_argument("ffn",type=int)
    p=a.parse_args();main(p.model,p.phase,p.micro,p.backend,p.ffn)
