"""vLLM Ouro with 96 separately loaded layers, one KV slot each."""
from copy import deepcopy
from torch import nn
from vllm.model_executor.models.ouro import OuroModel, OuroForCausalLM
from vllm.model_executor.models.ouro import ParallelLMHead, LogitsProcessor, maybe_prefix


class UntiedOuroBody(OuroModel):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        split = getattr(vllm_config.model_config.hf_config, 'independent_loop_norms', False)
        self.loop_norms = nn.ModuleList(deepcopy(self.norm) for _ in range(3 if split else 0))

    def forward(self,input_ids,positions,intermediate_tensors=None,inputs_embeds=None):
        assert self.start_layer==0 and self.end_layer==96
        h=inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        for begin in (0,24,48,72):
            residual=None
            for layer in self.layers[begin:begin+24]:
                h,residual=layer(positions,h,0,residual)
            loop = begin // 24
            norm = self.loop_norms[loop] if loop < len(self.loop_norms) else self.norm
            h,_=norm(h,residual)
        return h


class Ouro801UntiedForCausalLM(OuroForCausalLM):
    def __init__(self,*,vllm_config,prefix=""):
        nn.Module.__init__(self)
        config=vllm_config.model_config.hf_config
        assert config.num_hidden_layers==96 and config.total_ut_steps==1 and not config.tie_word_embeddings
        self.config=config
        self.quant_config=vllm_config.quant_config
        self.model=UntiedOuroBody(vllm_config=vllm_config,prefix=maybe_prefix(prefix,'model'))
        self.lm_head=ParallelLMHead(config.vocab_size,config.hidden_size,quant_config=self.quant_config,
                                   prefix=maybe_prefix(prefix,'lm_head'))
        self.logits_processor=LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors=self.model.make_empty_intermediate_tensors


def register():
    from vllm import ModelRegistry
    ModelRegistry.register_model('Ouro801UntiedForCausalLM','ouro801_untied_vllm:Ouro801UntiedForCausalLM')
