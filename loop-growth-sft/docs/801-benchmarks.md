# 801 微调的六项统一训推 Prompt 正式评测

本目录服务于论文中的 8 个 Method 2 模型：
- `Qwen3-4B-Base`：`original`、`loopres`、`loopres_growth`
- `Qwen3.5-2B-Base`：`original`、`loopres`、`loopres_growth`、`glm54`、`glm54_growth`

| Benchmark | 命令名 | 题数 | 每题采样 | 回答数 |
|---|---|---:|---:|---:|
| AIME26 | `aime26` | 30 | 32 | 960 |
| HMMT Feb 2025 | `hmmt_feb_2025` | 30 | 32 | 960 |
| HMMT Nov 2025 | `hmmt_nov_2025` | 30 | 32 | 960 |
| HMMT Feb 2026 | `hmmt_feb_2026` | 33 | 32 | 1,056 |
| IMO-AnswerBench | `imo` | 400 | 8 | 3,200 |
| GPQA-Diamond | `diamond` | 198 | 8 | 1,584 |
| **合计** | | **721** | | **8,720** |

## 统一训推 Prompt 与采样协议

- **100% 训推一致 Prompt**：`sft801/benchmarks.py`、`sft801/infer.py`、`sft801/eval_runtime/eval_worker.py` 与 `../Src/_common/eval_trainprompt/eval_qwen_tp.py` 全部统一从 `../Config/prompts/chatml_prompt.json` 加载逐字训练模板（与 `sft801/prepare.py` 逐 token 对齐）。
- **统一采样与判分**：`temperature=1.0`、`top_p=0.7`、`top_k` 关闭、生成上限统一为 `max_new_tokens=32768`、`seed = 42 + 100*q + repeat`，数学题使用 `math-verify==0.8.0`，GPQA-Diamond 匹配最终 `\boxed{}` 选项字母。

## 正式运行命令

```bash
# 推荐：论文实际使用的高吞吐连续批处理评估（vLLM 0.26.0 + GLM-5.4 Paged-KV）
python ../Src/_common/eval_trainprompt/eval_qwen_tp.py --model q3_loopres_growth
python ../Src/_common/eval_trainprompt/eval_qwen_tp.py --model q35_glm54_growth
python ../Src/_common/eval_trainprompt/score_all_tp.py --score --models q3_loopres_growth q35_glm54_growth

# 参考：Transformers 本地逐分片评估（同样使用逐字训练模板）
python -m sft801.benchmarks generate --checkpoint outputs/801/Qwen3-4B-Base/loopres_growth/latest \
  --final-only --batch-size 8 --assets ../Data/eval --output outputs/eval/Qwen3-4B-Base/loopres_growth
python -m sft801.benchmarks score --assets ../Data/eval --output outputs/eval/Qwen3-4B-Base/loopres_growth
```
