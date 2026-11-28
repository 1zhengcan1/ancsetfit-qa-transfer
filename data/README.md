# 数据集与可复现划分

本项目所用语料由 `fetch_assets.py` 从固定版本下载，随后由 `prepare_data.py` 转换。仓库提供完整下载清单、SHA256、划分清单、标签定义和清理审计，无需手动寻找数据。

| 数据 | 作用 | 固定版本来源 |
|---|---|---|
| QEvasion | 政治访谈回答清晰度三分类 | [ailsntua/QEvasion](https://huggingface.co/datasets/ailsntua/QEvasion/tree/3afc18f0b582b3cfdb927822cff57ddc6e871f9c) |
| Emotion | 原论文方法的六分类少样本复现 | [SetFit/emotion](https://huggingface.co/datasets/SetFit/emotion/tree/6c362e04d016f6b6a9377e85c3b944140f0b96c9) |
| QNLI | 问题与候选句是否包含答案的二分类迁移 | [nyu-mll/glue](https://huggingface.co/datasets/nyu-mll/glue/tree/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qnli) |

## 从下载到实验输入

```powershell
python fetch_assets.py --data-only
python prepare_data.py
```

下载的原始文件位于 `data/raw/`，保持原始内容并核验哈希；处理后的 `train.parquet`、`valid.parquet`、`test.parquet` 位于 `data/processed/<task>/`。已提交的 `*_ids.csv` 记录样本 ID、来源组、标签与问答哈希，可用于对照重新生成的划分。

QEvasion 按访谈 URL 分组，排除冲突标签、重复记录和与测试同源内容后，训练／验证／测试为 **2327／474／308** 条。模型不读取已有大模型预测、摘要和标注说明等字段。QNLI 按问题分组，训练／验证／测试为 **94230／10487／5463** 条；公开验证集用作测试，内部验证集从训练数据中划出。全部统计见 `split_audit.json`。

`source_cards/` 保存本次下载时的数据卡原文；数据许可和归属以原始数据提供者的声明为准。仓库不重复分发完整语料；下载脚本从上述原始来源获取指定版本。

## 反事实诊断

`diagnostics/counterfactuals.json` 包含固定的 30 组诊断编辑。每组保持回答不变，分别改写问题或替换问题，以检查预测是否在应稳定时稳定、在应改变时改变。这些文本及诊断标签由 AI 辅助编写，未经独立人工复核，不能作为官方测试集使用。具体样本及排除理由保留在 JSON 中。

## 逐样本预测中的文本

公开的 `results/**/predictions.csv` 只保留核验指标所需字段。若要按原脚本重新分析文本长度或误判，在数据准备后运行：

```powershell
python restore_prediction_text.py
```

该操作按唯一 ID 与本地测试集连接，恢复问答文本及分组信息；它不会重新生成预测或更改概率。
