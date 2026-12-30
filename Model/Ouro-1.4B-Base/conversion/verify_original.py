import json,os,sys
from pathlib import Path
from contextlib import ExitStack
from math import prod
import torch
from safetensors import safe_open

torch.set_num_threads(6)
home=Path(os.environ.get('LOOP_ROOT', Path(__file__).resolve().parents[3]))
src=home/'Checkpoints/Ouro-1.4B-Base/base'
prior=home/'Checkpoints/Ouro-1.4B-Base/expanded-init'
dst=prior
index=json.loads((dst/'model.safetensors.index.json').read_text())['weight_map']
cfg=json.loads((dst/'config.json').read_text())
assert cfg['total_ut_steps']==4 and cfg['num_hidden_layers']==24
inference_proof=json.loads((prior/'equivalence.json').read_text())
assert inference_proof['max_abs_logit_diff']==0.0
with safe_open(src/'model.safetensors',framework='pt',device='cpu') as original, ExitStack() as s:
 rt={name:s.enter_context(safe_open(dst/name,framework='pt',device='cpu')) for name in sorted(set(index.values()))}
 old_parameter_count=0
 new_parameter_count=0
 checked=0
 expected=set()
 for name in original.keys():
  t=original.get_tensor(name)
  old_parameter_count+=t.numel()
  if name.startswith('model.layers.'):
   key=name.split('.')
   destinations=['.'.join(key[:2]+[str(int(key[2])+24*i)]+key[3:]) for i in range(4)]
  else:destinations=[name]
  for d in destinations:
   expected.add(d)
   m=rt[index[d]].get_tensor(d)
   assert t.dtype==m.dtype and t.shape==m.shape and torch.equal(t,m),d
   checked+=1;new_parameter_count+=m.numel()
 assert expected==set(index)
 out=dict(base=str(src),init=str(dst),physical_layers=96,logical_depth=4*24,loop_norm_shared=True,
    base_parameters=old_parameter_count,expanded_parameters=new_parameter_count,exact_tensors_checked=checked,
    prior_r4_logits_max_abs_difference=inference_proof['max_abs_logit_diff'])
 print(json.dumps(out),flush=True)
 if len(sys.argv)>1:
  p=Path(sys.argv[1]);tmp=p.with_suffix('.tmp')
  tmp.write_text(json.dumps(out,indent=2)+'\n');tmp.replace(p)
