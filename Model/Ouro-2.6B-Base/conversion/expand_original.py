"""Bitwise expansion of the 48 Ouro layer tensors into four independent copies."""
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import fcntl,json,math,os,re,shutil,sys,time

root=Path(__file__).resolve().parent.parent
run=root/'packed_16to32/runs/o26_untied'
base=root.parents[1]/'model/Ouro-2.6B'
init=run/'init'
marker=run/'INIT_EQUIVALENT.json'
width=48
world=32
pat=re.compile(r'^model\.layers\.(\d+)\.')
cap=2*1024**3
buf=8*1024**2
def atom(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2)+'\n');t.replace(p)
def header(f):
 raw=f.read(8); assert len(raw)==8
 n=int.from_bytes(raw,'little')
 assert 8<n<100_000_000
 return json.loads(f.read(n)),8+n
def rename(key,n):
 m=pat.match(key)
 return key if m is None else key[:m.start(1)]+str(int(m[1])+width*n)+key[m.end(1):]
def write_header(f,keys):
 j=json.dumps({'__metadata__':{'format':'pt'},**keys},separators=(',',':')).encode()
 j+=b' '*((-len(j))%8)
 f.write(len(j).to_bytes(8,'little'));f.write(j)
def copy_code(dst):
 for name in ('config.json','configuration_ouro.py','modeling_ouro.py','merges.txt','vocab.json',
              'tokenizer.json','tokenizer_config.json','special_tokens_map.json'):
  shutil.copyfile(base/name,dst/name)
 f=dst/'modeling_ouro.py';s=f.read_text()
 patches=(
  ('OuroDecoderLayer(config, layer_idx)\n                for layer_idx in range(config.num_hidden_layers)',
   'OuroDecoderLayer(config, layer_idx % config.num_hidden_layers)\n                for layer_idx in range(config.num_hidden_layers * config.total_ut_steps)'),
  ('for decoder_layer in self.layers[: self.config.num_hidden_layers]:',
   'for decoder_layer in self.layers[current_ut*self.config.num_hidden_layers:(current_ut+1)*self.config.num_hidden_layers]:'))
 for a,b in patches:
  assert s.count(a)==1,a
  s=s.replace(a,b)
 f.write_text(s)
def verify_logic(dst):
 import torch
 from transformers import AutoConfig,AutoModelForCausalLM
 torch.set_num_threads(2); torch.manual_seed(42)
 def build(p):
  c=AutoConfig.from_pretrained(str(p),local_files_only=True,trust_remote_code=True)
  c.hidden_size=32;c.intermediate_size=64;c.num_attention_heads=4;c.num_key_value_heads=4
  c.head_dim=8;c.num_hidden_layers=3;c.layer_types=['full_attention']*3;c.max_window_layers=3
  c.vocab_size=96;c.max_position_embeddings=64;c.use_cache=False;c._attn_implementation='eager'
  return AutoModelForCausalLM.from_config(c,trust_remote_code=True).eval()
 a=build(base);b=build(dst)
 assert len(a.model.layers)==3 and len(b.model.layers)==12
 src=a.state_dict()
 out={}
 for k,v in src.items():
  m=pat.match(k)
  if m:
   for i in range(4):out[k[:m.start(1)]+str(int(m[1])+3*i)+k[m.end(1):]]=v
  else:out[k]=v
 b.load_state_dict(out,strict=True)
 assert len({b.model.layers[3*i].self_attn.q_proj.weight.data_ptr() for i in range(4)})==4
 with torch.inference_mode():
  ids=torch.tensor([[42,9,10,51,11,25],[16,32,8,9,18,42]],dtype=torch.long)
  kw=dict(exit_at_step=3,use_weighted_exit=False,use_cache=False)
  x=a(ids,**kw).logits;y=b(ids,**kw).logits
 assert torch.equal(x,y),float((x-y).abs().max())
 return float((x-y).abs().max())

def main():
 run.mkdir(parents=True,exist_ok=True)
 with (run/'INIT.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if marker.is_file():
   print(marker.read_text(),flush=True);return
  assert not init.exists(),init
  tmp=run/f'init_staging_{os.getpid()}'
  tmp.mkdir()
  copy_code(tmp)
  cfg=json.loads((tmp/'config.json').read_text())
  assert cfg['num_hidden_layers']==width and cfg['total_ut_steps']==4
  with (base/'model.safetensors').open('rb') as a:
   raw,off=header(a); meta=raw.pop('__metadata__',{})
   assert meta.get('format','pt')=='pt'
   assert {int(m[1]) for k in raw if (m:=pat.match(k))}==set(range(width))
   ordered=sorted(raw,key=lambda k:raw[k]['data_offsets'][0])
   by_src=defaultdict(list); shards=[]
   for r in range(4):
    d={};used=0
    for k in ordered:
     if r and not pat.match(k):continue
     x=raw[k];n=x['data_offsets'][1]-x['data_offsets'][0]
     if d and used+n>cap:shards.append(d);d={};used=0
     t=rename(k,r);d[t]={**x,'data_offsets':[used,used+n]}
     by_src[k].append((t,d));used+=n
    if d:shards.append(d)
   names={id(v):f'model-{i:05d}-of-{len(shards):05d}.safetensors' for i,v in enumerate(shards,1)}
   src_hash={};expected={}
   with ExitStack() as s:
    outputs={n:s.enter_context((tmp/n).open('wb',buffering=buf)) for n in names.values()}
    for shard in shards:write_header(outputs[names[id(shard)]],shard)
    for k in ordered:
     x=raw[k];start,end=x['data_offsets'];a.seek(off+start)
     expected.update({t:(names[id(d)],k) for t,d in by_src[k]})
     h=sha256(); left=end-start
     while left:
      z=a.read(min(buf,left));assert z
      h.update(z);left-=len(z)
      for _,dst in by_src[k]:outputs[names[id(dst)]].write(z)
     src_hash[k]=h.hexdigest()
  print('copies written',len(shards),flush=True)
  count=0;bytes_=0
  for ss in shards:
   name=names[id(ss)]
   with (tmp/name).open('rb') as f:
    hh,org=header(f);hh.pop('__metadata__')
    assert hh==ss
    for t in hh:
     st,en=hh[t]['data_offsets'];f.seek(org+st);left=en-st;h=sha256()
     assert expected[t][0]==name
     while left:
      z=f.read(min(buf,left));assert z
      h.update(z);left-=len(z)
     assert h.hexdigest()==src_hash[expected[t][1]],t
     count+=1;bytes_+=en-st
  weight_map={t:n for t,(n,k) in expected.items()}
  atom(tmp/'model.safetensors.index.json',{'metadata':{'total_size':bytes_},'weight_map':weight_map})
  logits=verify_logic(tmp)
  tmp.rename(init)
  net=sum(math.prod(x['shape']) for x in raw.values())
  expanded=sum(math.prod(raw[k]['shape']) for n,k in expected.values())
  out=dict(source=str(base),init=str(init),physical_layers=192,layers_per_iteration=48,logical_R=4,
           base_parameters=net,expanded_parameters=expanded,exact_tensors_checked=count,weight_bytes=bytes_,
           structural_cpu_r4_logits_max_abs_difference=logits,loop_norm_shared=True)
  assert count==len(expected) and expanded>9_000_000_000
  atom(marker,out);print(json.dumps(out),flush=True)
if __name__=='__main__':main()
