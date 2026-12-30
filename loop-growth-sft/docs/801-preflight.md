# 801 微调前等价性审计（Qwen3-4B-Base & Qwen3.5-2B-Base）

固定 801 留出测试集样本 `source_row = 25283`，包含完整题目、参考回答与结束标记。在单张 A100-80GB 上使用 BF16 前向与 FP32 softmax 逐位置比较共享循环与非绑定生长变体的全词表 logits 与概率（对应论文 Appendix Table 4）：

| 基座 | 配对 | 回答位置数 | 概率不同的位置数 | 最大绝对概率差 | 最大绝对 logit 差 |
|---|---|---:|---:|---:|---:|
| `Qwen3-4B-Base` | LoopRes Shared vs. Growth | 16,460 | 0 | 0.0 | 0.0 |
| `Qwen3.5-2B-Base` | LoopRes Shared vs. Growth | 16,537 | 0 | 0.0 | 0.0 |
| `Qwen3.5-2B-Base` | GLM-5.4 Shared vs. Growth | 16,537 | 0 | 0.0 | 0.0 |

复现命令：
```bash
python -m sft801.check_init --model Qwen3-4B-Base --source-row 25283
python -m sft801.check_init --model Qwen3.5-2B-Base --source-row 25283
```
