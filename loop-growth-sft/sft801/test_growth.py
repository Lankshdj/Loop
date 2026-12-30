"""Paired shared/physical correctness tests across the three native decoder families."""
from copy import deepcopy
from importlib import import_module
import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from sft801.growth import grow_core
from sft801.infer import generate
from sft801.train import TokenLoss
from loopres.model import LoopResConfig, LoopResForCausalLM
from loopres.qwen_backbones import HybridConfig, HybridLM, MoeConfig, MoeLM

glm = import_module("GLM5-4.modeling_loop")
variants = import_module("GLM5-4.modeling_variants")


class GrowthTest(unittest.TestCase):
    def test_paired_training_and_cached_inference(self):
        common = dict(num_hidden_layers=6, hidden_size=32, intermediate_size=64,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                      vocab_size=80, pad_token_id=0, attn_implementation="eager")
        moe = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16)
        hybrid = dict(linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
                      linear_num_value_heads=2, layer_types=["linear_attention", "full_attention"] * 3,
                      rope_parameters={"rope_type":"default", "rope_theta":10000, "mrope_section":[1,1,2]})
        ids = torch.tensor([[4, 8, 12, 16, 3, 7, 5]])
        for is_loopres, entries in [
            (True, [(LoopResForCausalLM, LoopResConfig, {}), (MoeLM, MoeConfig, moe), (HybridLM, HybridConfig, hybrid)]),
            (False, [(glm.LoopForCausalLM, glm.LoopConfig, {}),
                     (variants.HybridLoopLM, variants.HybridLoopConfig, hybrid)])]:
            for cls, config, args in entries:
                with self.subTest(model=cls.__name__):
                    torch.manual_seed(20)
                    bounds = (dict(loop_layers=[1,3], steps=3) if is_loopres else
                              dict(loop_start=1, loop_end=3, global_topk=2, local_window=3))
                    shared = cls(config(**common, **bounds, **args)).eval()
                    if is_loopres:
                        # Make per-pass routing observable even for misindexed, zero-initialized keys.
                        with torch.no_grad():
                            for n, p in shared.named_parameters():
                                if "key" in n and "layers." in n:
                                    p.normal_(std=0.13)
                    growth = grow_core(deepcopy(shared), loopres=is_loopres)
                    passes = 3 if is_loopres else 2
                    self.assertEqual(len(growth.model.layers), 6 + (passes-1)*2)
                    self.assertGreater(sum(p.numel() for p in growth.parameters()),sum(p.numel() for p in shared.parameters()))
                    with torch.no_grad():
                        logits = shared(ids, use_cache=False).logits
                        torch.testing.assert_close(growth(ids, use_cache=False).logits, logits, atol=0, rtol=0)
                        for m in (shared, growth):
                            torch.manual_seed(7)
                            sample = generate(m, ids[:, :2], 4, 1., 0.7, set())
                            if m is shared:
                                reference = sample
                            else:
                                self.assertEqual(sample, reference)
                        cache = None
                        chunks = []
                        for x in [ids[:,:3], *ids[:,3:].split(1, dim=1)]:
                            result = growth(x, past_key_values=cache, use_cache=True)
                            chunks.append(result.logits)
                            cache = result.past_key_values
                        torch.testing.assert_close(torch.cat(chunks,1), logits, atol=2e-5, rtol=2e-4)
                    # The shared gradient equals the sum of the physical gradients (same graph at initialization).
                    for model in (shared, growth):
                        model.train()
                        TokenLoss(model, not is_loopres)(ids, 2).backward()
                    weights = [growth.model.layers[1+2*i].post_attention_layernorm.weight for i in range(passes)]
                    self.assertEqual(len({w.data_ptr() for w in weights}), passes)
                    self.assertTrue(all(w.grad.abs().sum()>0 for w in weights))
                    torch.testing.assert_close(sum(w.grad for w in weights),shared.model.layers[1].post_attention_layernorm.weight.grad,
                                               atol=1e-6,rtol=2e-4)
                    before = weights[0].detach().clone()
                    torch.optim.SGD([weights[1]],lr=0.5).step()
                    torch.testing.assert_close(weights[0], before, atol=0, rtol=0)
                    self.assertFalse(torch.equal(weights[0], weights[1]))
                    with torch.no_grad(), tempfile.TemporaryDirectory() as dest:
                        growth.eval().save_pretrained(dest)
                        restored, info = AutoModelForCausalLM.from_pretrained(dest, trust_remote_code=True,
                                attn_implementation="eager", output_loading_info=True)
                        for key in ("missing_keys","unexpected_keys","mismatched_keys"):
                            self.assertFalse(info.get(key))
                        torch.testing.assert_close(restored.eval()(ids,use_cache=False).logits,
                                                   growth(ids,use_cache=False).logits, rtol=0, atol=0)
