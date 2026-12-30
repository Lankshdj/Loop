import tempfile
import unittest

import torch
from transformers import AutoModelForCausalLM

from loopres.qwen_backbones import HybridConfig, HybridLM, MoeConfig, MoeLM


class BackboneTest(unittest.TestCase):
    def test_forward_backward_cache_packing_and_reload(self):
        torch.manual_seed(21)
        common = dict(steps=3, loop_layers=[1, 5], num_hidden_layers=6, hidden_size=32,
                      intermediate_size=48, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, vocab_size=64, attn_implementation="eager", pad_token_id=0)
        variants = [(MoeLM, MoeConfig(**common, num_experts=4, num_experts_per_tok=2,
                                      moe_intermediate_size=16)),
                    (HybridLM, HybridConfig(**common, linear_key_head_dim=8,
                                           linear_value_head_dim=8, linear_num_key_heads=2,
                                           linear_num_value_heads=2, layer_types=["linear_attention",
                                           "full_attention","linear_attention"]*2,
                                           rope_parameters={"rope_type":"default", "rope_theta":10000,
                                                            "mrope_section":[1,1,2]}))]
        x = torch.tensor([[3, 5, 7, 11, 15, 19]])
        for cls, cfg in variants:
            with self.subTest(model=cls.__name__):
                m = cls(cfg)
                m(x, use_cache=False).logits.sum().backward()
                self.assertIsNotNone(m.model.layers[1].attn_content_key[2].grad)
                with torch.no_grad(), tempfile.TemporaryDirectory() as folder:
                    m.eval()
                    expected = m(x, use_cache=False).logits
                    packed = m(x, position_ids=torch.tensor([[0,1,2,0,1,2]]), use_cache=False)
                    torch.testing.assert_close(packed.logits[:,3:], m(x[:,3:], use_cache=False).logits)
                    prefix = m(x[:,:-1], use_cache=True)
                    step = m(x[:,-1:], past_key_values=prefix.past_key_values, use_cache=True)
                    torch.testing.assert_close(expected[:,-1:], step.logits, atol=2e-5, rtol=2e-4)
                    generated = m.generate(x, max_new_tokens=2, do_sample=False, eos_token_id=None)
                    self.assertEqual(generated.shape[1], x.shape[1] + 2)
                    m.save_pretrained(folder)
                    restored = AutoModelForCausalLM.from_pretrained(folder, attn_implementation="eager")
                    torch.testing.assert_close(restored(x, use_cache=False).logits, expected)
