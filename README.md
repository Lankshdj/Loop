# Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?

[![arXiv](https://img.shields.io/badge/arXiv-2612.45939-b31b1b.svg)](https://arxiv.org/abs/2612.45939)

Official code repository for **Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?**.

We conduct a controlled long-CoT supervised fine-tuning (SFT) study across six open-weight base models (16 fine-tuned models and 4 zero-shot looped bases) and six reasoning benchmarks (8,720 trajectories per model) to disentangle **parameter reuse** from **per-token compute scaling**. This repository is a code-only release covering model conversion, data preparation, training, evaluation, grading, and statistical analysis.

## Models Covered

| Method | Backbone | Variants | Effective Layers | SFT Checkpoint |
| :--- | :--- | :--- | :--- | :--- |
| **Method 1** *(Unrolling)* | `Nanbeige4.2-3B-Base` | Base, Shared, Expanded | `22 × 2` (44) | Step 525 (Epoch 5) |
| **Method 1** *(Unrolling)* | `Inkling-2-Mini-Base` | Base, Shared, Expanded | `6 + 12 × 3 + 6` (48) | Step 2,045 (Epoch 5) |
| **Method 1** *(Unrolling)* | `Ouro-1.4B-Base` | Base, Shared, Expanded | `24 × 4` (96) | Step 525 (Epoch 5) |
| **Method 1** *(Unrolling)* | `Ouro-2.6B-Base` | Base, Shared, Expanded | `48 × 4` (192) | Step 525 (Epoch 5) |
| **Method 2** *(Retrofitting)* | `Qwen3-4B-Base` | Vanilla, LoopRes Shared / Growth | `9 + 18 × 3 + 9` (72) | Step 525 (Epoch 5) |
| **Method 2** *(Retrofitting)* | `Qwen3.5-2B-Base` | Vanilla, LoopRes / GLM-style Shared & Growth | 48 / 33 | Step 525 (Epoch 5) |

## Repository Structure

- `Config/` — Training recipes, evaluation protocol, model comparison keys, runtime dependency lists (`Config/environments/`), and unified prompt templates (`Config/prompts/`).
- `Model/` — Method 1 model definitions, unrolling/conversion scripts, vLLM plugins, and Inkling inference engine.
- `Scripts/` — 801 dataset filtering, problem-disjoint splitting, tokenization, and initialization scripts.
- `Src/` — Method 1 training launchers, unified evaluation & `math-verify==0.8.0` grading (`Src/_common/eval_trainprompt/`), and unit tests.
- `loop-growth-sft/` — Method 2 (`Qwen3-4B-Base` and `Qwen3.5-2B-Base`) LoopRes/GLM-style training, pre-SFT equivalence audit, and evaluation runtime.
- `analysis/` — Statistical analysis script reproducing Tables 1–2 and 5–10 (6-benchmark macro averages, four-quadrant decomposition, and paired bootstrap tests).

## Dataset & Prompts

- **Training Data (801 Math SFT):** Starting from 38,741 complete math records (24,600 unique problems), filtering to `L ≤ 32,768` retains 15,284 trajectories (11,851 unique problems), split problem-disjointly into **13,324 train** (10,339 unique problems), **656 validation** (512 unique problems), and **1,304 test** (1,000 unique problems) trajectories (`13,071` train / `643` validation after `Inkling-2-Mini-Base` tokenization, per Appendix B).
- **Unified Prompts:** `Config/prompts/` uses the exact same task instruction across all models, formatted with each tokenizer's native ChatML, Nanbeige, or Inkling role delimiters, identical between training and evaluation.
- **Evaluation Benchmarks:** AIME26 (`30×32`), HMMT Feb 2025 (`30×32`), HMMT Nov 2025 (`30×32`), HMMT Feb 2026 (`33×32`), IMO-AnswerBench (`400×8`), and GPQA-Diamond (`198×8`) — 8,720 trajectories per model under `temperature=1.0`, `top_p=0.7`, `max_new_tokens=32768`, and `math-verify==0.8.0`.

## Quick Start

See `Config/environments/` for runtime dependencies and set `LOOP_ROOT` to your local workspace containing `Data/` and `Checkpoints/`.

### 1. Data Preparation & Initialization
```bash
# Tokenize 801 math SFT split
python Scripts/ouro/length_audit/length_audit.py plan
for shard in 00 01 02 03 04 05 06 07; do python Scripts/ouro/length_audit/length_audit.py work "$shard"; done
python Scripts/ouro/prepare_16to32.py
python Scripts/nanbeige/prepare.py
python Scripts/inkling/prepare.py && python Scripts/inkling/index_data.py

# Prepare & verify pre-SFT untied initialization (Method 1)
python Scripts/ouro/independent_norms.py prepare o14 && python Scripts/ouro/independent_norms.py verify o14
python Scripts/ouro/independent_norms.py prepare o26 && python Scripts/ouro/independent_norms.py verify o26
python Model/Nanbeige4.2-3B-Base/conversion/expand_original.py --probe-dir "$LOOP_ROOT/Data/dapo"
python Model/Inkling-2-Mini-Base/conversion/convert_base_to_bf16.py
```

### 2. Training
- **Nanbeige4.2-3B, Ouro-1.4B/2.6B, Qwen3-4B, Qwen3.5-2B:** 5 epochs (525 steps), global batch size 128, peak LR `4e-5` → `4e-6` (10-step warmup, cosine decay).
- **Inkling-2-Mini-Base:** 5 epochs (2,045 steps), global batch size 32, peak LR `2e-5` (router LR `0.5×`, 196-step warmup, truncated cosine decay to `1.576e-6`).

```bash
# Method 1 (remove --show on allocated distributed nodes)
Src/Nanbeige4.2-3B-Base/expanded_sft/train.sh full --show
Src/Ouro-1.4B-Base/expanded_sft/train.sh full --show
Src/Ouro-2.6B-Base/expanded_sft/train.sh full --show
Src/Inkling-2-Mini-Base/expanded_sft/train.sh full --show

# Method 2 (run inside loop-growth-sft/)
cd loop-growth-sft
python -m sft801.prepare --assets "$LOOP_ROOT/Data/801"
python -m sft801.check_init --model Qwen3-4B-Base --source-row 25283
python -m sft801.check_init --model Qwen3.5-2B-Base --source-row 25283
bash sft801/launch_a100.sh Qwen3-4B-Base loopres_growth --output outputs/801/Qwen3-4B-Base/loopres_growth
bash sft801/launch_a100.sh Qwen3.5-2B-Base glm54_growth --output outputs/801/Qwen3.5-2B-Base/glm54_growth
cd ..
```

### 3. Evaluation, Grading & Statistical Analysis
```bash
# Generate trajectories (remove --dry-run to execute)
Src/Nanbeige4.2-3B-Base/inference/expanded.sh --dry-run
Src/Ouro-1.4B-Base/inference/expanded.sh --dry-run
Src/Inkling-2-Mini-Base/inference/expanded.sh --dry-run
python Src/_common/eval_trainprompt/eval_qwen_tp.py --model q3_loopres_growth --ckpt /path/to/checkpoint

# Grade with math-verify==0.8.0
python Src/_common/eval_trainprompt/score_all_tp.py --out-root Outputs/runs/eval_trainprompt --score --results Outputs/scores

# Recompute Tables 1–2 and 5–10 (10,000 paired bootstrap resamples)
python3 analysis/analyze.py --scores Outputs/scores --draws 10000 --seed 20261229
```

## Citation

```bibtex
@article{chen2026loopcot,
  title={Does Looping Really Reduce Chain-of-Thought Length in Reasoning LLMs?},
  author={Chen, Xiaoyang and He, Zefeng and Zhang, Xinyu and Chai, Yunkai and Zheng, Dehong and Yang, Jingyi and Zhu, Tong and Li, Yafu and Luo, Yun and Cheng, Yu},
  journal={arXiv preprint arXiv:2612.45939},
  year={2026}
}
```
