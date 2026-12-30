"""Qwen GLM sparse attention: bound intermediate K/V and accumulate their adjoints by token."""
import copy
import importlib
import math
import torch
import triton
import triton.language as tl

glm=importlib.import_module('GLM5-4.modeling_loop')
reference=glm.sparse_attention
native_select=glm.select_keys

@triton.jit
def _reduce_bank(pointers, order, partial, target, SIZE:tl.constexpr, DIM:tl.constexpr,
                 STRIDE_B:tl.constexpr, STRIDE_Q:tl.constexpr, STRIDE_K:tl.constexpr,
                 HEAD_DIM:tl.constexpr, STRIDE_H:tl.constexpr, STRIDE_D:tl.constexpr,
                 WIDTH:tl.constexpr, QUERIES:tl.constexpr, GROUP:tl.constexpr, BLOCK:tl.constexpr):
    # CSR groups use descending query tile, then ascending index within the tile.
    token=tl.program_id(0)
    lo=tl.load(pointers+token); stop=tl.load(pointers+token+1)
    col=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    if lo<stop:
        accum=tl.load(target+token*DIM+col,mask=col<DIM,other=0).to(tl.float32)
        value=tl.full((BLOCK,),0,tl.float32); oldgroup=-1
        while lo<stop:
            slot=tl.load(order+lo); s=(slot//WIDTH)%QUERIES
            group=(s//GROUP).to(tl.int32)
            if group != oldgroup:
                accum=(accum+value).to(tl.bfloat16).to(tl.float32)
                value=tl.full((BLOCK,),0,tl.float32)
            loc=(slot//(QUERIES*WIDTH))*STRIDE_B+s*STRIDE_Q+(slot%WIDTH)*STRIDE_K
            v=tl.load(partial+loc+(col//HEAD_DIM)*STRIDE_H+(col%HEAD_DIM)*STRIDE_D,mask=col<DIM,other=0).to(tl.float32)
            value=(value+v).to(tl.bfloat16).to(tl.float32)
            oldgroup=group;lo+=1
        tl.store(target+token*DIM+col,accum+value,mask=col<DIM)

def scatter(dk,dv,gk,gv,ids,group):
    b,n,width=ids.shape
    length=gk.size(1)
    ordinal=(torch.arange(n,device=ids.device)//group).view(1,n,1)
    bank_id=ids+torch.arange(b,device=ids.device).view(b,1,1)*length
    groups=triton.cdiv(n,group)
    keys=(bank_id*groups+groups-1-ordinal).flatten()
    ordered,order=keys.sort(stable=True)
    pointers=torch.searchsorted(ordered,torch.arange(b*length+1,device=ids.device)*groups)
    dim=gk.size(2)*gk.size(3)
    for x,t in ((dk,gk),(dv,gv)):
        _reduce_bank[(b*length,triton.cdiv(dim,256))](pointers,order,x,t,b*length,dim,
                  *x.stride()[:3],x.size(-1),*x.stride()[3:],width,n,group,256,num_warps=4)

def mix(q,k,v,valid):
    groups=q.size(1)//k.size(3)
    grouped=q.transpose(1,2).unflatten(2,(k.size(3),groups))
    scores=torch.einsum('bqhgd,bqshd->bqhgs',grouped,k).float()/math.sqrt(q.size(-1))
    mask=valid[:,:,None,None,:]
    probs=scores.masked_fill(~mask,torch.finfo(scores.dtype).min).softmax(-1).masked_fill(~mask,0).to(v.dtype)
    return torch.einsum('bqhgs,bqshd->bqhgd',probs,v).flatten(2,3).transpose(1,2)

def gather_parts(k,v,lk,lv,valid,pos,ids,window,origin):
    keys=glm.gather_bank(k,ids); vals=glm.gather_bank(v,ids)
    visibility=valid[:,None,:].expand(-1,ids.size(1),-1).gather(-1,ids)&(ids<=pos[:,None])
    local_ids=None
    if lk is not None:
        local_pos=pos[:,None]-torch.arange(min(window,lk.shape[2]),device=pos.device)
        local_ids=(local_pos-origin).clamp(0,lk.shape[2]-1).expand(ids.size(0),-1,-1)
        keys=torch.cat((keys,glm.gather_bank(lk,local_ids)),dim=2)
        vals=torch.cat((vals,glm.gather_bank(lv,local_ids)),dim=2)
        visibility=torch.cat((visibility,(local_pos>=origin)&valid[:,local_pos.clamp_min(0)]),dim=-1)
    return keys,vals,visibility,local_ids

def choose(q,k,valid,pos,count):
    pool=k.detach().mean(1,dtype=torch.float32) if k.shape[2]>count else None
    base=torch.arange(k.shape[2],device=k.device)
    return torch.cat([native_select(q[:,:,i:i+16],pool,valid[:,None,:]&(base<=pos[i:i+16,None]),count)
                      for i in range(0,q.shape[2],16)],dim=1)

class SparseUpdate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,valid,pos,ids,lk,lv,origin,window,tile,group):
        ctx.save_for_backward(q,k,v,valid,pos,ids,lk,lv);ctx.parameters=(origin,window,tile,group)
        parts=[]
        for start in range(0,q.size(2),tile):
            sl=slice(start,start+tile)
            a,b,mask,_=gather_parts(k,v,lk,lv,valid,pos[sl],ids[:,sl],window,origin)
            parts.append(mix(q[:,:,sl],a,b,mask))
        return torch.cat(parts,dim=2)

    @staticmethod
    def backward(ctx,dy):
        q,k,v,valid,pos,ids,lk,lv=ctx.saved_tensors
        origin,window,tile,group=ctx.parameters
        banks=[k,v]+([] if lk is None else [lk,lv])
        grad_banks=[torch.zeros_like(x.transpose(1,2),memory_format=torch.contiguous_format) for x in banks]
        dq=torch.empty_like(q)
        for start in reversed(range(0,q.size(2),tile)):
            sl=slice(start,start+tile);idx=ids[:,sl]
            a,b,mask,local_ids=gather_parts(k,v,lk,lv,valid,pos[sl],idx,window,origin)
            with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                qq=q[:,:,sl].detach().requires_grad_()
                a=a.detach().requires_grad_();b=b.detach().requires_grad_()
                y=mix(qq,a,b,mask)
                dx,dk,dv=torch.autograd.grad(y,(qq,a,b),dy[:,:,sl])
            dq[:,:,sl]=dx
            top=idx.size(-1)
            scatter(dk[:,:,:top],dv[:,:,:top],*grad_banks[:2],idx,group)
            if lk is not None:scatter(dk[:,:,top:],dv[:,:,top:],*grad_banks[2:],local_ids,group)
        grads=[x.transpose(1,2) for x in grad_banks]
        return dq,*grads[:2],None,None,None,*(grads[2:] if lk is not None else (None,None)),None,None,None,None

def install(model,method):
    from .routing import stable
    glm.select_keys=stable
    group=int(method.removeprefix('seg'))
    def sparse(q,global_kv,valid,pos,cfg,reused=None,local=None):
        if not q.is_cuda or q.dtype!=torch.bfloat16:
            return reference(q,global_kv,valid,pos,cfg,reused,local)
        idx=choose(q,global_kv[0],valid,pos,cfg.global_topk) if reused is None else reused
        y=SparseUpdate.apply(q,*global_kv,valid,pos,idx,*(local if local is not None else (None,None,0)),
                             cfg.local_window,256,group)
        return y,idx if reused is None else None
    glm.sparse_attention=sparse
