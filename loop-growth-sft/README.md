# loop-growth-sft (Method 2: Qwen3-4B-Base & Qwen3.5-2B-Base)

在同一份 801 数学监督数据上对比论文中的两个标准非循环基座（`Qwen3-4B-Base` 与 `Qwen3.5-2B-Base`）的原版微调、循环改造（LoopRes / GLM-5.4）与对应非绑定深度生长（Untied Growth）。共同训练入口为 `sft801/train.py`，超参数由 `sft801/recipe.json` 定义。

| 基座 | 原版层数 | LoopRes 前／核心×3／尾 | LoopRes 生长层数／总参数 | GLM-5.4 前／核心×2／尾 | GLM-5.4 生长层数／总参数 |
|---|---:|---|---:|---|---:|
| `Qwen3-4B-Base` | 36 | 9／18×3／9 | 72／7.657B | — | — |
| `Qwen3.5-2B-Base` | 24 | 6／12×3／6 | 48／3.256B | 8／9×2／7 | 33／2.398B |

参数量按模型配置实例化后统计独立参数，`Qwen3.5-2B-Base` 仅计文本主干。每一对共享版与生长版执行相同的层次序：生长版在创建优化器前精确复制每遍核心权重，此后各副本拥有独立的梯度与优化器状态（微调前全词表最大 logit 差为 `0.0`）。导出时 `num_hidden_layers` 为物理层数，`independent_core=true` 标记生长结构。

## 数据准备（严格复用 801 划分与统一训练 Prompt）

运行 `python -m sft801.prepare --assets ../Data/801`，使用与 Ouro 完全一致的 `13,324 / 656 / 1,304` 按题隔离划分与 `Config/prompts/chatml_prompt.json` 模板为 `Qwen3-4B-Base` 与 `Qwen3.5-2B-Base` 分别编码。

## A100 正式训练

- `Qwen3-4B-Base`：`original`、`loopres`、`loopres_growth`（16×A100，global batch 128，5 epochs，525 steps，lr `4e-5 → 4e-6`）
- `Qwen3.5-2B-Base`：`original`、`loopres`、`loopres_growth`、`glm54`、`glm54_growth`（8×A100，global batch 128，5 epochs，525 steps，lr `4e-5 → 4e-6`，长序列 DeltaNet 使用 `fla-core==0.4.2`）

```bash
bash sft801/launch_a100.sh Qwen3-4B-Base loopres --output outputs/801/Qwen3-4B-Base/loopres
bash sft801/launch_a100.sh Qwen3-4B-Base loopres_growth --output outputs/801/Qwen3-4B-Base/loopres_growth
bash sft801/launch_a100.sh Qwen3.5-2B-Base glm54 --output outputs/801/Qwen3.5-2B-Base/glm54
bash sft801/launch_a100.sh Qwen3.5-2B-Base glm54_growth --output outputs/801/Qwen3.5-2B-Base/glm54_growth
```

## 微调前等价性审计（Table 4）

```bash
python -m sft801.check_init --model Qwen3-4B-Base --source-row 25283 --output outputs/preflight/4b-init.json
python -m sft801.check_init --model Qwen3.5-2B-Base --source-row 25283 --output outputs/preflight/35-2b-init.json
```

## 统一训推 Prompt 正式评测（8,720 条/模型）

正式论文结果由仓库内置的 `Src/_common/eval_trainprompt/eval_qwen_tp.py`（调用 `sft801/eval_runtime/` 的 vLLM 0.26.0 与 GLM-5.4 Paged-KV 引擎）产生，与 `sft801/benchmarks.py`、`sft801/infer.py` 均严格采用 `Config/prompts/chatml_prompt.json` 逐字训练模板，采样参数统一为 `temperature=1.0, top_p=0.7, max_new_tokens=32768`，评分统一使用 `math-verify==0.8.0`。详见 [801 评测说明](docs/801-benchmarks.md)。
