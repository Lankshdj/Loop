"""Compare multi-tile full/sliding attention and gradients to the HF Inkling equations."""
import unittest
from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopRelativePositionBias, eager_attention_forward,
)
from inkling_attention import training_attention


class InklingAttentionTest(unittest.TestCase):
    def test_chunk_boundaries_and_gradients(self):
        torch.manual_seed(42)
        for window in (None, 17):
            with self.subTest(window=window):
                length = 79
                h = torch.randn(1, length, 16, requires_grad=True)
                q = torch.randn(1, 4, length, 8, requires_grad=True)
                k = torch.randn(1, 2, length, 8, requires_grad=True)
                v = torch.randn_like(k, requires_grad=True)
                cfg = SimpleNamespace(hidden_size=16, d_rel=4, rel_l2_clip_threshold=1.0)
                relative = Inkling2LoopRelativePositionBias(cfg, 4, 19, False)
                torch.nn.init.normal_(relative.proj, std=.2)
                sink = torch.nn.Linear(16, 4, bias=False)
                layer = SimpleNamespace(training=True, num_key_value_groups=2, relative_position_bias=relative,
                                        sliding_window=window, sink_proj=sink, scaling=8**-.5)
                pos = torch.arange(length)[None]
                d = pos.T - pos
                mask = (d < 0) if window is None else ((d < 0) | (d >= window))
                mask = torch.zeros_like(d, dtype=q.dtype).masked_fill(mask, -torch.inf)[None,None]
                ref, _ = eager_attention_forward(layer, q, k, v, mask, layer.scaling,
                        position_bias=relative(h, d, pos), sinks=sink(h).transpose(1,2).unsqueeze(-1))
                out = training_attention(layer, q, k, v, h, pos, chunk=24)
                torch.testing.assert_close(out,ref,rtol=2e-5,atol=2e-6)
                grad = torch.randn_like(out)
                weights = [h,q,k,v,*relative.parameters(),*sink.parameters()]
                want = torch.autograd.grad(ref, weights, grad)
                got = torch.autograd.grad(out, weights, grad)
                for a,b in zip(got,want):
                    torch.testing.assert_close(a,b,rtol=3e-5,atol=8e-6)


if __name__ == "__main__":
    unittest.main()
