from pathlib import Path
import json, torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM
p=Path(__file__).resolve().parent
src=p.parents[1]/'model/Ouro-1.4B'
d=p/'init'
state=load_file(str(src/'model.safetensors'))
index={}
for r in range(4):
 shard={}
 for name,t in state.items():
  if name.startswith('model.layers.'):
   parts=name.split('.');parts[2]=str(int(parts[2])+24*r);key='.'.join(parts)
  elif r==0:key=name
  else:continue
  shard[key]=t
 file=f'model-{r+1:05}-of-00004.safetensors'
 save_file(shard,str(d/file),metadata={'format':'pt'})
 index.update(dict.fromkeys(shard,file))
(d/'model.safetensors.index.json').write_text(json.dumps({'metadata':{},'weight_map':index}))
del state,shard
ids=torch.tensor([[42,100,501,802,903,128]],device='cuda')
def logits(path):
 m=AutoModelForCausalLM.from_pretrained(path,trust_remote_code=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
 with torch.inference_mode():return m(ids,exit_at_step=3,use_cache=False,use_weighted_exit=False).logits.float().cpu()
a=logits(src);z=logits(d)
torch.testing.assert_close(a,z,atol=0,rtol=0)
(p/'equivalence.json').write_text(json.dumps({'max_abs_logit_diff':(a-z).abs().max().item(),'token_ids':ids.tolist()}))
