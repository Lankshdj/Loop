"""GPU regression for the SFT export consumed by benchmarks (torchrun, one GPU)."""
from importlib import import_module
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast

from sft801.growth import grow_core
from sft801.infer import generate, stop_ids
from sft801.train import save, shard


@unittest.skipUnless(torch.cuda.is_available() and "LOCAL_RANK" in os.environ, "run under torchrun on CUDA")
class ExportTest(unittest.TestCase):
    def test_trained_glm_export_and_decode(self):
        glm = import_module("GLM5-4.modeling_loop")
        dist.init_process_group("nccl")
        self.addCleanup(dist.destroy_process_group)
        mesh = init_device_mesh("cuda", (1,))
        torch.manual_seed(42)
        config = glm.LoopConfig(num_hidden_layers=4, hidden_size=32, intermediate_size=64,
                                num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                                loop_start=1, loop_end=3, vocab_size=64, eos_token_id=3)
        raw_tok = Tokenizer(WordLevel({"[UNK]": 0, "<|im_end|>": 1, "2": 2, "[EOS]": 3},
                                      unk_token="[UNK]"))
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw_tok, unk_token="[UNK]", eos_token="[EOS]",
                                            additional_special_tokens=["<|im_end|>"])
        net = shard(grow_core(glm.LoopForCausalLM(config), loopres=False), "glm54_growth", mesh)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1)
        ids = torch.tensor([[4, 5, 6, 7, 8, 9]], device="cuda")
        net(ids, 2).backward()
        opt.step()
        schedule.step()
        with TemporaryDirectory() as tmp:
            for resumable, link in [(True, "latest"), (False, "best_val")]:
                save(net, opt, schedule, tokenizer, Path(tmp), 1, .5, 0, {}, resumable)
                export = (Path(tmp) / link).resolve()
                loaded, info = AutoModelForCausalLM.from_pretrained(export, trust_remote_code=True,
                                                dtype=torch.bfloat16, output_loading_info=True)
                for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
                    self.assertFalse(info.get(key))
                stops = stop_ids(loaded, AutoTokenizer.from_pretrained(export, config=loaded.config), export)
                self.assertEqual(stops, {1, 3})
                self.assertEqual((export / "state").is_dir(), resumable)
                tokens = generate(loaded.cuda().eval(), ids, 2, 1., .7, stops, include_stop=True)
                self.assertTrue(1 <= len(tokens) <= 2)


if __name__ == "__main__":
    unittest.main()
