"""Check the independent exits, also on a clean checkout with only a Base checkpoint."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Scripts" / "ouro"))
from independent_norms import write_weights


class OuroExpansionTest(unittest.TestCase):
    def test_layers_and_exit_norms(self):
        for sharded in (True, False):
            with self.subTest(sharded=sharded), tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                out = base / "expanded"
                out.mkdir()
                shared = {"model.norm.weight": torch.tensor([1.5, 0.25]),
                          "model.layers.0.input_layernorm.weight": torch.tensor([3., 4.]),
                          "model.layers.1.input_layernorm.weight": torch.tensor([5., 6.]),
                          "lm_head.weight": torch.ones(2, 2)}
                if sharded:
                    weight_map = {}
                    for i, (key, tensor) in enumerate(shared.items()):
                        file = f"base-{i}.safetensors"
                        save_file({key: tensor}, base / file)
                        weight_map[key] = file
                    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
                else:
                    save_file(shared, base / "model.safetensors")
                write_weights(base, out, width=2, loops=4)
                index = json.loads((out / "model.safetensors.index.json").read_text())["weight_map"]
                state = {}
                for file in set(index.values()):
                    state.update(load_file(out / file))
                self.assertEqual(set(index), set(state))
                self.assertEqual(len(state), 8 + 4 + 1)
                for i in range(8):
                    self.assertTrue(torch.equal(state[f"model.layers.{i}.input_layernorm.weight"],
                                                shared[f"model.layers.{i % 2}.input_layernorm.weight"]))
                exits = [state[f"model.loop_norms.{i}.weight"] for i in range(3)] + [state["model.norm.weight"]]
                self.assertTrue(all(torch.equal(x, shared["model.norm.weight"]) for x in exits))
                exits[1].zero_()
                for i in (0, 2, 3):
                    self.assertTrue(torch.equal(exits[i], shared["model.norm.weight"]))


if __name__ == "__main__":
    unittest.main()
