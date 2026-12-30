"""Engine factories taken from the 801 evaluation workers."""
from importlib.metadata import version
import json
from pathlib import Path


def ouro14_shared(cfg):
    from vllm import LLM
    assert version('vllm')=='0.26.0'
    extra={}
    if cfg.get('backend'):extra['attention_backend']=cfg['backend']
    if cfg.get('kv_cache_dtype'):extra['kv_cache_dtype']=cfg['kv_cache_dtype']
    if cfg.get('block_size'):extra['block_size']=int(cfg['block_size'])
    if cfg.get('graphs'):extra['cudagraph_capture_sizes']=cfg['graphs']
    if cfg.get('async_scheduling', True):extra['async_scheduling']=True
    engine=LLM(model=cfg['weights'],trust_remote_code=True, tensor_parallel_size=1, dtype='bfloat16',
        max_model_len=cfg['max_model_len'],gpu_memory_utilization=cfg['gpu_mem'],
        max_num_seqs=cfg['max_num_seqs'],max_num_batched_tokens=cfg['max_num_batched_tokens'],
        generation_config='vllm',seed=42,enable_prefix_caching=cfg.get('prefix_cache',False),enable_chunked_prefill=True,
        speculative_config=None,hf_overrides={'total_ut_steps':4,'early_exit_step':3},
        worker_extension_cls='worker_extension.OuroInspection',disable_log_stats=False,**extra)
    info=engine.collective_rpc('inspect_ouro_model')[0]
    assert info['total_ut_steps']==info['kv_attention_slots_per_layer']==4
    assert info['physical_layers']==(24 if cfg['tag']=='o14' else 48)
    return engine,info


def ouro26_shared(cfg):
    from vllm import LLM
    import torch
    assert version('vllm')=='0.26.0'
    assert cfg['tp'] in (1,2,4) and torch.cuda.device_count()==cfg['tp']
    assert all('A100' in torch.cuda.get_device_name(i) for i in range(cfg['tp']))
    extra={}
    if cfg.get('backend'):extra['attention_backend']=cfg['backend']
    if cfg.get('kv_cache_dtype'):extra['kv_cache_dtype']=cfg['kv_cache_dtype']
    if cfg.get('block_size'):extra['block_size']=int(cfg['block_size'])
    if cfg.get('graphs'):extra['cudagraph_capture_sizes']=cfg['graphs']
    if cfg.get('async_scheduling', True):extra['async_scheduling']=True
    v=LLM(model=cfg['weights'],trust_remote_code=True,tensor_parallel_size=cfg['tp'],dtype='bfloat16',
          max_model_len=cfg['max_model_len'],gpu_memory_utilization=cfg['mem'],
          max_num_seqs=cfg['seq'],max_num_batched_tokens=cfg['bt'],generation_config='vllm',seed=42,
          enable_prefix_caching=cfg.get('prefix',False),enable_chunked_prefill=True,speculative_config=None,
          hf_overrides={'total_ut_steps':4,'early_exit_step':3},
          worker_extension_cls='worker_extension.OuroInspection',disable_log_stats=False,**extra)
    ins=v.collective_rpc('inspect_ouro_model')
    assert all(x['total_ut_steps']==x['kv_attention_slots_per_layer']==4 and x['physical_layers']==48 for x in ins),ins
    return v,dict(inspection=ins,gpu=torch.cuda.get_device_name())


def ouro14_expanded(path,untied,cfg,eager=False):
    from vllm import LLM
    import torch
    tp=int(cfg.get('tp',1))
    assert version('vllm')=='0.26.0' and tp in (1,2,4) and torch.cuda.device_count()==tp and all('A100' in torch.cuda.get_device_name(i) for i in range(tp))
    over={'total_ut_steps':4,'early_exit_step':3}
    if untied:
        split=bool(json.loads((Path(path)/'config.json').read_text()).get('independent_loop_norms',False))
        over={'independent_loop_norms':split,'num_hidden_layers':96,'total_ut_steps':1,'early_exit_step':0,
              'max_window_layers':96,'layer_types':['full_attention']*96,
              'architectures':['Ouro801UntiedForCausalLM']}
    extra={}
    if cfg.get('backend'):extra['attention_backend']=cfg['backend']
    if cfg.get('kv_cache_dtype'):extra['kv_cache_dtype']=cfg['kv_cache_dtype']
    if cfg.get('block_size'):extra['block_size']=int(cfg['block_size'])
    if cfg.get('graphs'):extra['cudagraph_capture_sizes']=cfg['graphs']
    if cfg.get('async_scheduling', True):extra['async_scheduling']=True
    model=LLM(model=str(path),trust_remote_code=True,tensor_parallel_size=tp,dtype='bfloat16',
              max_model_len=cfg['ctx'],gpu_memory_utilization=cfg.get('mem',.96),
              max_num_seqs=cfg['seq'],max_num_batched_tokens=cfg['bt'],generation_config='vllm',seed=42,
              enable_prefix_caching=cfg.get('prefix_cache',False),enable_chunked_prefill=True,speculative_config=None,
              enforce_eager=eager,hf_overrides=over,worker_extension_cls='worker_extension.OuroInspection',
              disable_log_stats=False,**extra)
    v=model.collective_rpc('inspect_ouro_model')[0]
    assert v['physical_layers']==(96 if untied else 24)
    assert v['total_ut_steps']==v['kv_attention_slots_per_layer']==(1 if untied else 4)
    if untied: assert v['exit_norms']==(4 if split else 1),v
    return model,dict(inspection=v,gpu=torch.cuda.get_device_name())


def ouro26_expanded(path,untied,cfg,eager=False):
    from vllm import LLM
    import torch
    tp=int(cfg.get('tp',1))
    assert version('vllm')=='0.26.0' and tp in (1,2,4,8) and torch.cuda.device_count()==tp and all('A100' in torch.cuda.get_device_name(i) for i in range(tp))
    over={'total_ut_steps':4,'early_exit_step':3}
    if untied:
        split=bool(json.loads((Path(path)/'config.json').read_text()).get('independent_loop_norms',False))
        over={'independent_loop_norms':split,'num_hidden_layers':192,'total_ut_steps':1,'early_exit_step':0,
              'max_window_layers':192,'layer_types':['full_attention']*192,
              'architectures':['Ouro26UntiedForCausalLM']}
    extra={}
    if cfg.get('backend'):extra['attention_backend']=cfg['backend']
    if cfg.get('kv_cache_dtype'):extra['kv_cache_dtype']=cfg['kv_cache_dtype']
    if cfg.get('block_size'):extra['block_size']=int(cfg['block_size'])
    if cfg.get('graphs'):extra['cudagraph_capture_sizes']=cfg['graphs']
    if cfg.get('async_scheduling', True):extra['async_scheduling']=True
    model=LLM(model=str(path),trust_remote_code=True,tensor_parallel_size=tp,dtype='bfloat16',
              max_model_len=cfg['ctx'],gpu_memory_utilization=cfg.get('mem',.95),
              max_num_seqs=cfg['seq'],max_num_batched_tokens=cfg['bt'],generation_config='vllm',seed=42,
              enable_prefix_caching=cfg.get('prefix_cache',False),enable_chunked_prefill=True,speculative_config=None,
              enforce_eager=eager,hf_overrides=over,worker_extension_cls='worker_extension.OuroInspection',
              disable_log_stats=False,**extra)
    v=model.collective_rpc('inspect_ouro_model')[0]
    assert v['physical_layers']==(192 if untied else 48)
    assert v['total_ut_steps']==v['kv_attention_slots_per_layer']==(1 if untied else 4)
    if untied: assert v['exit_norms']==(4 if split else 1),v
    return model,dict(inspection=v,gpu=torch.cuda.get_device_name())


def nanbeige(mode,path,cfg, max_length):
    import torch
    from vllm import LLM,ModelRegistry
    assert version("vllm")=="0.26.0" and torch.cuda.device_count()==1
    assert "A100" in torch.cuda.get_device_name(),torch.cuda.get_device_name()
    ModelRegistry.register_model("NanbeigeForCausalLM","native_nanbeige_eval:NanbeigeForCausalLM")
    over=dict()
    if mode=="expanded":
        over=dict(num_hidden_layers=44,num_loops=1,untied_decoder_visits=44)
    else:
        over=dict(num_hidden_layers=22,num_loops=2)
    opts={}
    if cfg.get("backend"):opts["attention_backend"]=cfg["backend"]
    if not cfg["eager"]:opts["cudagraph_capture_sizes"]=[1,2,4,8,16,32]
    g=LLM(model=str(path),trust_remote_code=True,dtype="bfloat16",skip_tokenizer_init=True,
          max_model_len=max_length,
          tensor_parallel_size=1,max_num_seqs=cfg["seq"],max_num_batched_tokens=cfg["bt"],
          gpu_memory_utilization=cfg["mem"],enable_prefix_caching=True,enable_chunked_prefill=True,
          enforce_eager=cfg["eager"],generation_config="vllm",seed=42,hf_overrides=over,
          speculative_config=None,disable_log_stats=False,**opts)
    class_report=g.llm_engine.vllm_config.model_config.hf_config
    actual=(class_report.num_hidden_layers,class_report.num_loops,getattr(class_report,"untied_decoder_visits",0))
    assert actual==((44,1,44) if mode=="expanded" else (22,2,0)),actual
    return g,torch.cuda.get_device_name()
