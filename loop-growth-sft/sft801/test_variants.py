"""Small real native modules: gradient flow, cache semantics and HF round-trip (Qwen3 & Qwen3.5)."""
import importlib
import tempfile
import unittest
import torch
from transformers import AutoModelForCausalLM
from sft801.train import RECIPE, TokenLoss, windows

m_loop = importlib.import_module("GLM5-4.modeling_loop")
v = importlib.import_module("GLM5-4.modeling_variants")


class VariantTest(unittest.TestCase):
    def test_short_batch_masks_prompts_and_padding(self):
        torch.manual_seed(19)
        cfg = m_loop.LoopConfig(
            num_hidden_layers=4, hidden_size=32, intermediate_size=64,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            vocab_size=70, loop_start=1, loop_end=3, global_topk=8,
        )
        net = TokenLoss(m_loop.LoopForCausalLM(cfg), True)
        ids = torch.tensor([[10, 11, 12, 13], [20, 21, 22, 0]])
        labels = torch.tensor([[-100, -100, 12, 13], [-100, 21, 22, -100]])
        reference = net(ids[:1], 2) + net(ids[1:2, :3], 1)
        combined = net(ids, 0, short_labels=labels)
        torch.testing.assert_close(combined, reference)
        param = net.model.gates[0].weight
        expected = torch.autograd.grad(reference, param)[0]
        torch.testing.assert_close(torch.autograd.grad(combined, param)[0], expected)

    def test_dense_and_hybrid(self):
        common = dict(
            num_hidden_layers=6, hidden_size=32, intermediate_size=64,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            vocab_size=70, pad_token_id=0, loop_start=1, loop_end=5,
            global_topk=3, local_window=2,
        )
        for cls, cfg in [
            (m_loop.LoopForCausalLM, m_loop.LoopConfig(**common)),
            (
                v.HybridLoopLM,
                v.HybridLoopConfig(
                    **common,
                    linear_key_head_dim=8, linear_value_head_dim=8,
                    linear_num_key_heads=2, linear_num_value_heads=2,
                    layer_types=["linear_attention", "full_attention", "linear_attention"] * 2,
                    rope_parameters={"rope_type": "default", "rope_theta": 10000, "mrope_section": [1, 1, 2]},
                ),
            ),
        ]:
            with self.subTest(model=cls.__name__):
                torch.manual_seed(42)
                m = cls(cfg)
                ids = torch.tensor([[4, 8, 10, 5, 21, 19]])
                TokenLoss(m, True)(ids, 2).backward()
                self.assertTrue(all(g.weight.grad.abs().sum() > 0 for g in m.gates))
                with torch.no_grad(), tempfile.TemporaryDirectory() as folder:
                    m.eval()
                    logits = m(ids).logits
                    prefix = m(ids[:, :2], use_cache=True)
                    chunk = m(ids[:, 2:], past_key_values=prefix.past_key_values, use_cache=True)
                    torch.testing.assert_close(chunk.logits, logits[:, 2:], atol=2e-5, rtol=2e-4)
                    result = m(ids[:, :3], use_cache=True)
                    for j in range(3, ids.size(1)):
                        result = m(ids[:, j:j + 1], past_key_values=result.past_key_values, use_cache=True)
                        torch.testing.assert_close(result.logits, logits[:, j:j + 1], atol=2e-5, rtol=2e-4)
                    m.save_pretrained(folder)
                    restored, info = AutoModelForCausalLM.from_pretrained(
                        folder, trust_remote_code=True, output_loading_info=True
                    )
                    self.assertFalse(info["missing_keys"] or info["unexpected_keys"])
                    torch.testing.assert_close(restored.eval()(ids).logits, logits)

    def test_overflow_coverage(self):
        for size in [32767, 32768, 33017, 33205, 65537]:
            spans = windows(size, 244, 32768)
            supervised = []
            for start, end, prefix in spans:
                self.assertLessEqual(end - start, 32768)
                self.assertGreater(prefix, 0)
                supervised.extend(range(start + prefix, end))
            self.assertEqual(supervised, list(range(244, size)))

    def test_geometry(self):
        for depth, interval in [(36, (12, 25)), (24, (8, 17))]:
            c = m_loop.LoopConfig(num_hidden_layers=depth)
            self.assertEqual((c.loop_start, c.loop_end), interval)
        self.assertEqual(RECIPE["global_batch"] // RECIPE["world_size"], 8)


if __name__ == "__main__":
    unittest.main()
