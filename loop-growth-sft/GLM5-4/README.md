# GLM5-4 · Qwen3.5-2B-Base 两轮循环改造与生长

本目录实现论文中 `Qwen3.5-2B-Base` 的类 GLM-5.4 两轮循环改造（`glm54`）与对应非绑定生长（`glm54_growth`）。在 `Qwen3.5-2B-Base` 的 24 个物理文本层上，按 GLM-5.4 的 `26 / 28 / 24` 相对深度划分为前段 `[0, 8)`、两轮核心 `[8, 17)`、后段 `[17, 24)`，总计 `33` 个等效层（生长版独立参数量 `2.398B`）。

## 结构与初始化

- 两轮各持有一个独立的可学习逐 token 标量门：`g = sigmoid(linear(RMSNorm(x)))`，其中 RMSNorm 增益初始全 1（`eps=1e-5`），线性层权重与偏置全零初始化使初始门值为 `0.5`，残差更新为 `x + g * (candidate - x)`。
- 核心中的全注意力层在第一轮按各头平均 `Q·K` 选取全局因果前缀 top-64 位置并缓存 KV，第二轮复用第一轮全局 KV 与索引并拼接自身最近 128 token 局部滑窗；Gated DeltaNet 线性注意力层保持原生递推，两轮使用独立卷积与递推缓存。

## 转换、核验与训练

```bash
python convert.py --source ../LoopRes/checkpoints/Qwen3.5-2B-Base --output checkpoints/801-affine/Qwen3.5-2B-Base
python verify_init.py checkpoints/801-affine/Qwen3.5-2B-Base
python test_loop.py
```

正式 801 SFT 与评测分别通过 `../sft801/launch_a100.sh Qwen3.5-2B-Base {glm54,glm54_growth}` 和 `../../Src/_common/eval_trainprompt/eval_qwen_tp.py` 执行。
