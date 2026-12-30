# LoopRes 论文基座配置（Qwen3-4B-Base & Qwen3.5-2B-Base）

本目录保留论文使用的两组 LoopRes 基座配置文件（两个核心块重复三轮、窗口为一轮、单遍尾段输出）：

| 基座 | 配置文件 | 前段／核心／尾段 | 每 token 逻辑层数 |
|---|---|---:|---:|
| `Qwen3-4B-Base` | `qwen3-4b.yaml` | `9 / 18 / 9` | `72` |
| `Qwen3.5-2B-Base` | `qwen35-2b.yaml` | `6 / 12 / 6` | `48` |

本论文 801 控变量 SFT 对照统一由 `../../sft801/launch_a100.sh`（训练）与 `../../../Src/_common/eval_trainprompt/eval_qwen_tp.py`（统一训推 Prompt 评测）启动。
