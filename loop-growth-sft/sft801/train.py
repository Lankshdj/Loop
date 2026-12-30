"""Ouro-2.6B's 801 SFT recipe for native, LoopRes and GLM5-4 Qwen text models."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
from functools import partial
from importlib import import_module
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import uuid

import numpy as np
import pyarrow as pa
import torch
from torch import distributed as dist, nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, get_scheduler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"LoopRes"))
from loopres.export_weights import EXPORT_RAM_LIMIT, gather_export_weights
from loopres.model import build
from sft801.growth import grow_core
from scripts.train import save_state, load_state

RECIPE = json.loads((ROOT/"sft801/recipe.json").read_text())
VARIANTS = ("original", "loopres", "loopres_growth", "glm54", "glm54_growth")


class Rows:
    def __init__(self, path):
        self.table = pa.ipc.open_file(pa.memory_map(str(path),"r")).read_all()
        self.lengths = self.table.column("length").to_numpy()
        self.prompts = self.table.column("prompt_tokens").to_numpy()

    def batch(self, i, device, window=None):
        # Ouro micro-batch 1: a packed stream contains exactly one whole document.
        if i < 0:
            return torch.tensor([[1,2]], device=device), 2
        ids = self.table.column("input_ids")[i].values.to_numpy()
        if window is None:
            start, stop, prefix = 0, len(ids), int(self.prompts[i])
        else:
            start, stop, prefix = window
        return torch.tensor(ids[start:stop],dtype=torch.long,device=device)[None], prefix


def windows(length, prefix, cap):
    """Supervise every response token exactly once with bounded, overlapping causal windows."""
    stop = min(length, cap)
    result = [(0, stop, prefix)]
    while stop < length:
        end = min(length, stop + cap // 2)
        start = end - cap
        result.append((start, end, stop-start))
        stop = end
    return result



def update_order(rows, epoch, cfg):
    count = cfg["global_batch"]
    ids = torch.randperm(len(rows.lengths),generator=torch.Generator().manual_seed(cfg["seed"]+epoch)).tolist()
    ids.extend([-1]*(-len(ids)%count))
    for start in range(0,len(ids),count):
        # Equivalent to the reference's balanced layout when micro-batch is one.
        yield sorted(ids[start:start+count],key=lambda i: rows.lengths[i] if i>=0 else 2,reverse=True)


class TokenLoss(nn.Module):
    def __init__(self, model, glm):
        super().__init__()
        self.model = model
        self.glm = glm

    def forward(self, ids, prompt, next_token=False, short_labels=None):
        if self.glm:
            hidden = self.model(input_ids=ids,use_cache=False,return_hidden=True)
        else:
            hidden = self.model.model(input_ids=ids,use_cache=False).last_hidden_state
        if next_token:
            return self.model.lm_head(hidden[:,-1])
        if short_labels is None:
            positions, targets = hidden[:,prompt-1:-1], ids[:,prompt:]
        else:
            keep = short_labels[:, 1:] != -100
            positions = hidden[:, :-1][keep].unsqueeze(0)
            targets = short_labels[:, 1:][keep].unsqueeze(0)
        if targets.numel()==0:
            # Still run the same root module (and LM head) for FSDP on the padded tail.
            return self.model.lm_head(hidden[:,:1]).float().sum()*0
        def ce(x,y):
            return nn.functional.cross_entropy(self.model.lm_head(x).squeeze(0).float(),y.flatten(),reduction="sum")
        losses = []
        for x,y in zip(positions.split(256,1),targets.split(256,1)):
            losses.append(checkpoint(ce,x,y,use_reentrant=False) if torch.is_grad_enabled() else ce(x,y))
        return torch.stack(losses).sum()


def load_model(args):
    family, first, end = RECIPE["models"][args.model]
    base_root = Path(os.environ.get("QWEN_BASE_ROOT", str(ROOT / "LoopRes/checkpoints")))
    source = args.source or (base_root / args.model)
    if args.variant in ("glm54", "glm54_growth"):
        path = args.init or ROOT/"GLM5-4/checkpoints/801-affine"/args.model
        # Existing shared exports bundle their historical Python code. Load the
        # weights with the local growth-aware class so new exports carry that code.
        module, name = {
            "qwen3": ("modeling_loop", "LoopForCausalLM"),
            "qwen3_5": ("modeling_variants", "HybridLoopLM"),
        }[family]
        cls = getattr(import_module("GLM5-4." + module), name)
        config = json.loads((path / "config.json").read_text())
        if config["model_type"] != cls.config_class.model_type:
            raise ValueError("GLM initialization does not match the requested backbone")
        if "gate_norm_eps" not in config:
            raise ValueError("Legacy GLM gate initialization. Run GLM5-4/convert.py on the Qwen Base checkpoint.")
        model, info = cls.from_pretrained(path, dtype=torch.bfloat16, output_loading_info=True)
        if any(info.get(k) for k in ("missing_keys","unexpected_keys","mismatched_keys")):
            raise ValueError(f"Invalid converted checkpoint: {info}")
        if args.variant == "glm54_growth":
            grow_core(model, loopres=False)
        return model, path
    attention = "sdpa" if family == "qwen3_5" else "flash_attention_2"
    options = dict(name=str(source),backbone_type=family,attn_implementation=attention)
    if args.variant in ("loopres", "loopres_growth"):
        options.update(loop_layers=[first,end],steps=3,attn_res_blocks=2,previous_step=1)
    model = build(options, torch.bfloat16)
    if args.variant == "loopres_growth":
        grow_core(model, loopres=True)
    return model, source


def shard(model, variant, mesh, offload_alternate=False, profile=None):
    model.gradient_checkpointing_enable({"use_reentrant":False})
    model.model.gradient_checkpointing = True
    wrap = partial(fully_shard,mesh=mesh,reshard_after_forward=True,
                   mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16,reduce_dtype=torch.float32))
    glm = variant in ("glm54", "glm54_growth")
    net = TokenLoss(model, glm)
    # Place the root without moving CPU-offloaded DTensors back to the GPU.
    stack = model.model.layers
    model.model.layers = nn.ModuleList()
    net.to(device=mesh.device_type,dtype=torch.float32)
    model.model.layers = stack
    for index,layer in enumerate(stack):
        policy = {}
        if offload_alternate and index % 2:
            from torch.distributed.fsdp import CPUOffloadPolicy
            policy["offload_policy"] = CPUOffloadPolicy(pin_memory=False)
        layer.to(device=mesh.device_type,dtype=torch.float32)
        wrap(layer, reshard_after_forward=profile.layer_reshard if profile else True, **policy)
        if glm:
            # All projections, norms, MLP and any activation recomputation must
            # use the same FSDP layer lifetime, including both core passes.
            from torch.distributed.fsdp import register_fsdp_forward_method
            layer.glm_step = lambda apply, *inputs: apply(*inputs)
            register_fsdp_forward_method(layer, "glm_step")
    wrap(net, reshard_after_forward=profile.root_reshard if profile else True)
    return net


@torch.no_grad()
def validate(net, rows, rank, world):
    net.eval()
    totals = torch.zeros(2,dtype=torch.float64,device="cuda")
    for offset in range(0,len(rows.lengths),world):
        i = offset+rank
        ids = list(range(offset,min(offset+world,len(rows.lengths))))
        batches = [windows(rows.lengths[k],rows.prompts[k],RECIPE["max_length"]) for k in ids]
        loss = 0
        for n in range(max(map(len,batches))):
            real = rank<len(batches) and n<len(batches[rank])
            inp,prompt = rows.batch(i if real else -1,"cuda",batches[rank][n] if real else None)
            with torch.autocast("cuda",torch.bfloat16):
                part = net(inp,prompt)
            if real:
                loss = loss+part
        if i<len(rows.lengths):
            totals[0] += loss / int(rows.lengths[i]-rows.prompts[i])
            totals[1] += 1
    dist.all_reduce(totals)
    net.train()
    result = (totals[0]/totals[1]).item()
    if not math.isfinite(result):
        raise FloatingPointError("Non-finite validation loss")
    return result


def save(net, optimizer, scheduler, tok, dest, step, best, rank, plan, resumable, *, checkpoint_moments=nullcontext):
    # Publish the checkpoint only after every rank finishes its part.
    name = "latest" if resumable else "best_val"
    run_id = [uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(run_id, src=0)
    path = dest/f"{name}-step-{step}-{run_id[0]}"
    tmp = dest/("."+path.name+".partial")
    if rank==0:
        tmp.mkdir(exist_ok=False)
    scratch = tmp / ".export-buffer"
    tensors = gather_export_weights(net, scratch, rank, EXPORT_RAM_LIMIT)
    if rank==0:
        m = net.model
        # save_pretrained mutates config.dtype and auto_map. Never pass the
        # training config to the exporter, even when saving more than once.
        export_config = deepcopy(m.config)
        export_config.dtype = torch.bfloat16
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []), torch.device("meta"):
            shell = type(m)(export_config).to(torch.bfloat16)
        if m.config.tie_word_embeddings:
            if not torch.equal(tensors["model.embed_tokens.weight"],tensors["lm_head.weight"]):
                raise ValueError("Diverged tied weights")
            del tensors["lm_head.weight"]
        gen_config = getattr(shell, "generation_config", None) or GenerationConfig.from_model_config(m.config)
        gen_config.eos_token_id = list(dict.fromkeys([tok.convert_tokens_to_ids("<|im_end|>"),tok.eos_token_id]))
        shell.save_pretrained(tmp,state_dict=tensors,max_shard_size="2GB")
        gen_config.save_pretrained(tmp)
        tok.save_pretrained(tmp)
        del tensors,shell
        if scratch.exists():
            shutil.rmtree(scratch)
    dist.barrier()
    meta = dict(step=step,best=best,plan=plan,scheduler=scheduler.state_dict())
    if resumable:
        with checkpoint_moments():
            save_state(tmp,net,optimizer,meta,rank,True)
    if rank==0:
        link = dest/name
        old = link.resolve() if link.is_symlink() else None
        if not resumable:
            (tmp/"validation.json").write_text(json.dumps(dict(step=step,loss=best)))
        tmp.rename(path)
        new_link = dest/f".{path.name}.link"
        new_link.symlink_to(path.name)
        new_link.replace(link)
        if old and old!=path and old.parent==dest:
            shutil.rmtree(old)
    dist.barrier()


def main(*, on_update=None, profile_override=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,choices=RECIPE["models"])
    p.add_argument("--variant",required=True,choices=VARIANTS)
    p.add_argument("--data",type=Path,default=ROOT/"data/801")
    p.add_argument("--output",type=Path)
    p.add_argument("--source",type=Path)
    p.add_argument("--init",type=Path,help="Converted GLM-style checkpoint")
    p.add_argument("--a100", action="store_true", help="Apply the production A100 execution settings")
    p.add_argument("--latest-weights-only",action="store_true",help=argparse.SUPPRESS)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--show",action="store_true")
    a=p.parse_args()
    if a.latest_weights_only and int(os.environ.get("RANK", "0")) == 0:
        print("Legacy --latest-weights-only flag: latest now also includes the optimizer and training state.", flush=True)
    profile = None
    cfg = RECIPE
    if a.a100:
        from sft801.a100.profile import for_model
        profile = (profile_override or for_model)(a.model, a.variant)
        cfg = dict(RECIPE, world_size=profile.world_size)
    if a.show:
        print(json.dumps(dict(model=a.model,variant=a.variant,**{k:v for k,v in cfg.items() if k!="models"}),indent=2))
        return
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank,world = dist.get_rank(),dist.get_world_size()
    if world!=cfg["world_size"]:
        raise ValueError(f"Expected {cfg['world_size']} GPUs, got {world}")
    family = "qwen35" if a.model.startswith("Qwen3.5") else "qwen3"
    manifest=json.loads((a.data/"manifest.json").read_text())
    train,val = [Rows(a.data/family/f"{s}.arrow") for s in ("train","validation")]
    if any(manifest["kept"][k] != v for k,v in manifest["original"].items()):
        raise ValueError("Prepared data omits Ouro trajectories; regenerate it")
    dest = (a.output or ROOT/"outputs/801"/a.model/a.variant).resolve()
    if rank==0:
        dest.mkdir(parents=True,exist_ok=a.resume)
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32=True
    mesh=init_device_mesh("cuda",(world,))
    model,source=load_model(a)
    if profile:
        from sft801.a100.profile import install
        install(model, a.variant, profile)
    net=shard(model,a.variant,mesh,offload_alternate=False,profile=profile)
    dist.barrier()
    tok=AutoTokenizer.from_pretrained(source, config=model.config)
    from sft801.prepare import digest
    if digest(Path(source)/"tokenizer.json")!=manifest["tokenizers"][family]:
        raise ValueError("Tokenizer does not match the prepared data")
    optimizer=torch.optim.AdamW(net.parameters(),lr=cfg["learning_rate"],betas=tuple(cfg["adam_betas"]),
                                eps=cfg["adam_epsilon"],weight_decay=cfg["weight_decay"],fused=True)
    per_epoch=math.ceil(len(train.lengths)/cfg["global_batch"])
    total=per_epoch*cfg["epochs"]
    scheduler=get_scheduler("cosine_with_min_lr",optimizer,num_warmup_steps=cfg["warmup_steps"],
                            num_training_steps=total,scheduler_specific_kwargs={"min_lr_rate":cfg["min_lr_rate"]})
    plan=dict(model=a.model,variant=a.variant,recipe=cfg,rows=len(train.lengths),data=manifest)
    if a.variant in ("glm54", "glm54_growth"):
        plan["gate_norm_eps"] = model.config.gate_norm_eps
        plan["initial_gate"] = model.config.initial_gate
    start,best=0,float("inf")
    if a.resume:
        ck=dest/"latest"
        saved=json.loads((ck/"trainer.json").read_text())
        if saved.get("weights_only"):
            raise ValueError("Exact training resume requires an optimizer checkpoint")
        if saved["plan"]!=plan:
            raise ValueError("Resume recipe or data mismatch")
        record=load_state(ck,net,optimizer,rank)
        start,best=record["step"],record["best"]
        scheduler.load_state_dict(record["scheduler"])
        best_file = dest/"best_val/validation.json"
        if best_file.is_file():
            best = min(best,json.loads(best_file.read_text())["loss"])
    checkpoint_moments = nullcontext
    if profile and profile.cpu_moments:
        from sft801.a100.optimizer import offload_moments
        checkpoint_moments = offload_moments(optimizer)
    net.train()
    for epoch in range(cfg["epochs"]):
        for number,update in enumerate(update_order(train,epoch,cfg)):
            step=epoch*per_epoch+number+1
            if step<=start:
                continue
            if profile:
                torch.cuda.synchronize()
                update_started = time.monotonic()
            ntokens=int(sum(train.lengths[i]-train.prompts[i] for i in update if i>=0))
            loss_sum=torch.zeros((),device="cuda")
            for offset in range(0,len(update),world):
                group=update[offset:offset+world]
                batches=[windows(train.lengths[i],train.prompts[i],cfg["max_length"]) if i>=0 else [] for i in group]
                count=max(1,max(map(len,batches)))
                for n in range(count):
                    real=n<len(batches[rank])
                    net.set_requires_gradient_sync((profile is not None and profile.sync_every_microbatch) or (offset+world==len(update) and n+1==count))
                    ids,prefix=train.batch(group[rank] if real else -1,"cuda",batches[rank][n] if real else None)
                    with torch.autocast("cuda",torch.bfloat16):
                        loss=net(ids,prefix)
                    (loss*(world/ntokens)).backward()
                    loss_sum+=loss.detach()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["max_grad_norm"],error_if_nonfinite=False)
            if isinstance(norm,DTensor):
                norm=norm.full_tensor()
            if not torch.isfinite(norm).item():
                raise FloatingPointError(f"Non-finite gradient norm at step {step}")
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            dist.all_reduce(loss_sum)
            metrics=dict(step=step,loss=loss_sum.item()/ntokens,lr=scheduler.get_last_lr()[0],grad_norm=norm.item())
            if profile:
                torch.cuda.synchronize()
                seconds = torch.tensor(time.monotonic() - update_started, device="cuda", dtype=torch.float64)
                dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
                metrics.update(step_seconds=seconds.item(), global_rows=len(update), reply_tokens=ntokens)
            if on_update is not None:
                on_update(net, val, metrics, dest, cfg)
            if step%cfg["eval_steps"]==0 or step==total:
                metrics["val_loss"]=validate(net,val,rank,world)
                if metrics["val_loss"]<best:
                    best=metrics["val_loss"]
            if step%cfg["save_steps"]==0 or step==total:
                save(net,optimizer,scheduler,tok,dest,step,best,rank,plan,True,checkpoint_moments=checkpoint_moments)
            if rank==0:
                print(json.dumps(metrics),flush=True)
                with (dest/"metrics.jsonl").open("a") as f:
                    f.write(json.dumps(metrics)+"\n")
    dist.destroy_process_group()


if __name__=="__main__":
    main()
