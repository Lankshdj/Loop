"""Verify 100% training/inference prompt consistency and repo cleanliness across all 6 paper base models."""
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Src/_common"))
sys.path.insert(0, str(REPO_ROOT / "Src/_common/eval_trainprompt"))
sys.path.insert(0, str(REPO_ROOT / "loop-growth-sft"))


class PaperRepoIntegrityTest(unittest.TestCase):
    def test_chatml_prompt_matches_between_train_and_all_eval_paths(self):
        import common_tp
        from sft801 import benchmarks as qwen_bench

        sample_q = "Find all integers $n$ such that $n^2 + 2n + 2$ divides $n^3 + 4n^2 + 4n - 14$."
        chatml_cfg = json.loads((REPO_ROOT / "Config/prompts/chatml_prompt.json").read_text(encoding="utf-8"))
        expected = chatml_cfg["input_prefix"] + sample_q + chatml_cfg["input_suffix"]

        # 1. Unified Method-1 & Method-2 train-prompt evaluator (common_tp)
        self.assertEqual(common_tp.render_train_prompt_text("chatml", sample_q), expected)
        # 2. Method-2 reference benchmark runner (sft801/benchmarks.py) across math and GPQA
        self.assertEqual(qwen_bench.prompt("aime26", sample_q), expected)
        self.assertEqual(qwen_bench.prompt("diamond", sample_q), expected)

    def test_nanbeige_and_inkling_prompts_match_canonical_templates(self):
        import common_tp

        sample_q = "What is 2 + 2?"
        nb_cfg = json.loads((REPO_ROOT / "Config/prompts/nanbeige_prompt.json").read_text(encoding="utf-8"))
        self.assertEqual(
            common_tp.render_train_prompt_text("nanbeige", sample_q),
            nb_cfg["prefix"] + sample_q + nb_cfg["suffix"],
        )
        ink_cfg = json.loads((REPO_ROOT / "Config/prompts/inkling_prompt.json").read_text(encoding="utf-8"))
        self.assertEqual(
            common_tp.render_train_prompt_text("inkling", sample_q),
            ink_cfg["prefix"].replace("QQQQUESTION", sample_q),
        )

    def test_only_paper_models_registered(self):
        import layout
        import eval_qwen_tp
        import eval_vllm_ouro_nb_tp
        import score_all_tp

        self.assertEqual(
            layout.NAMES,
            {
                "o14": "Ouro-1.4B-Base",
                "o26": "Ouro-2.6B-Base",
                "nb": "Nanbeige4.2-3B-Base",
                "ink": "Inkling-2-Mini-Base",
            },
        )
        qwen_recipe = json.loads((REPO_ROOT / "loop-growth-sft/sft801/recipe.json").read_text())
        self.assertEqual(sorted(qwen_recipe["models"]), ["Qwen3-4B-Base", "Qwen3.5-2B-Base"])
        self.assertEqual(
            sorted(eval_qwen_tp.MODEL_SPECS),
            [
                "q35_glm54",
                "q35_glm54_growth",
                "q35_loopres",
                "q35_loopres_growth",
                "q35_original",
                "q3_loopres",
                "q3_loopres_growth",
                "q3_original",
            ],
        )
        self.assertEqual(len(eval_vllm_ouro_nb_tp.MODEL_SPECS), 9)  # 3 bases + 6 SFT (Nanbeige, Ouro-1.4B, Ouro-2.6B)
        self.assertEqual(len(score_all_tp.PAPER_MODELS), 20)  # 4 bases + 16 fine-tuned models

    def test_no_excluded_model_directories_present(self):
        forbidden = [
            "Config/SenseNova-Loop-9B",
            "Config/Inkling-2-Mini",
            "Model/SenseNova-Loop-9B",
            "Model/Inkling-2-Mini",
            "Src/SenseNova-Loop-9B",
            "Src/Inkling-2-Mini",
            "Scripts/sense_ink",
            "loop-growth-sft/LoopRes/configs/paper/qwen3-8b.yaml",
            "loop-growth-sft/LoopRes/configs/paper/qwen3-30b-a3b.yaml",
        ]
        for rel in forbidden:
            self.assertFalse((REPO_ROOT / rel).exists(), f"Excluded path still exists: {rel}")


if __name__ == "__main__":
    unittest.main()
