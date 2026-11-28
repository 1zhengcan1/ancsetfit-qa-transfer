# AncSetFit：对话问答回避检测与跨场景迁移

自然语言处理课程项目。复现 EMNLP 2023 论文 **Anchoring Fine-tuning of Sentence Transformer with Semantic Label Information for Efficient Truly Few-shot Classification** 的核心训练方法，并应用于政治访谈回答清晰度分类和 QNLI 答案包含关系判断。训练、推理与评估均在本机完成，不调用在线大模型推理 API。

## 项目解决什么问题

政治访谈中，回答可能谈到了同一话题，却没有提供提问者所需的信息。本项目输入“问题＋回答”，区分明确回答、模糊回答和明确不回答；再将文本表示迁移到 QNLI，判断候选句是否包含问题的答案。

AncSetFit 用类别描述作为语义锚点，通过三元组损失调整文本编码器，再训练逻辑回归分类头。项目设置 TF-IDF、冻结 MPNet、SetFit 等对照，检验类别描述在少样本下的帮助，以及跨任务迁移的边界。

## 主要结果

| 实验设置 | 指标 | 结果 |
|---|---|---:|
| Emotion 每类 2 条，SetFit，3 种子均值 | Accuracy | 0.3163 |
| Emotion 每类 2 条，AncSetFit，3 种子均值 | Accuracy | 0.5023 |
| QEvasion TF-IDF unigram＋LR | Macro-F1 | 0.4376 |
| QEvasion AncSetFit 表示＋全量 LR | Macro-F1 | 0.4210 |
| QNLI 源标签直接映射 | Macro-F1 | 0.4797 |
| QNLI 源 AncSetFit 表示＋目标全量 LR | Macro-F1 | 0.7276 |
| QNLI 通用 MPNet 表示＋目标全量 LR | Macro-F1 | 0.7315 |

共完成 **68 个评价设置、31 次编码器微调**。全量分类头和少样本比较的监督预算不同，应分别理解。源模型在目标任务重训分类头后明显改善，但尚未超过通用 MPNet 表示，说明此处提升主要来自目标任务适配。详细方法、误判分析、反事实诊断和 10%／30%／100% 标注效率实验见 [报告与 PPT](reports/)。

![QEvasion 模型比较](figures/04_model_comparison.png)

## 仓库内容

| 路径 | 内容 |
|---|---|
| `experiment.py` | AncSetFit／SetFit、编码器、全量分类头、标注效率实验 |
| `prepare_data.py` | 字段适配、去重、冲突清理、按来源分组划分 |
| `classical_baselines.py` | 多数类与 TF-IDF 基线 |
| `diagnostics.py` | 反事实编辑、截断、分组和词汇特征诊断 |
| `predict.py` | 训练后单条问答推理 |
| `data/` | 数据版本、来源说明、划分清单及诊断编辑集 |
| `models/` | 模型配置、训练配置、样本 ID；不包含大型权重 |
| `results/` | 原始实测指标、逐样本标签／概率、复核记录 |
| `figures/` | 根据真实结果生成的 PNG 和 SVG 分析图 |
| `reports/` | 重写后的两份报告 PDF 与汇报 PPT |
| `references/AncSetfit_original/` | 固定提交版本的作者参考代码及原许可证 |

`results/**/predictions.csv` 保留样本 ID、真实标签、预测类别和类别概率，省去多次重复的语料全文。原始数据按下述固定版本下载后，可用 `restore_prediction_text.py` 重新关联问答文本。完整语料、模型权重、虚拟环境和中间缓存均在本地生成，不纳入 Git 仓库。

## 先检查已提交结果（无需 GPU）

只需 Python 3，即可重新计算 68 个设置的 Accuracy、Macro-F1、混淆矩阵并检查概率和样本 ID：

```powershell
python check_results.py
```

## 环境与数据准备

原实验环境：Windows、Python 3.12、PyTorch 2.7.1＋CUDA 12.8、RTX 5060 Laptop GPU（8 GB）。训练流程包含 CUDA 检查；CPU 可核验提交结果，但这里未验证完整 CPU 训练流程。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe fetch_assets.py
.\.venv\Scripts\python.exe prepare_data.py
```

`fetch_assets.py` 按 `data/download_manifest.json` 中固定的提交版本下载 MPNet、QEvasion、Emotion 和 QNLI，并用 `data/asset_sha256.json` 核对文件。首次下载需要联网；实验使用本地模型。只查看数据时可运行 `fetch_assets.py --data-only`；下载后可运行 `fetch_assets.py --check-only` 再次核对。

数据来源、类别和划分说明见 [data/README.md](data/README.md)。不需要自行收集或手动标注训练集。

## 重新训练与迁移

**完整实验矩阵**在独立的 `rerun/` 目录运行，避免已有结果触发训练代码的跳过逻辑：

```powershell
.\.venv\Scripts\python.exe reproduce.py --output rerun
```

此命令依次执行数据准备、传统基线、神经模型实验、迁移、标注效率、诊断、绘图和结果核验。新模型和结果保存在 `rerun/`；重复实验时使用另一个空输出目录。

**较小的代表性复现**重新完成源任务训练和目标分类头训练，比较 6 个对应设置：

```powershell
.\.venv\Scripts\python.exe run_fresh_pipeline.py
```

它写入 `reproduction_check/`，不会重新训练全部三个种子的矩阵。原实验在同一机器重跑得到相同预测；不同硬件或软件环境不保证逐位相同，脚本检查的容差为概率最大差小于 0.01、预测一致率至少 99%。

完整复现完成后可对单条问答推理：

```powershell
$env:COURSE_PROJECT_ROOT=(Resolve-Path .\rerun).Path
.\.venv\Scripts\python.exe predict.py --task qevasion --question "Will the project finish this year?" --answer "Yes, it will finish in December."
.\.venv\Scripts\python.exe predict.py --task qnli --question "When will the project finish?" --answer "The project will finish in December."
Remove-Item Env:\COURSE_PROJECT_ROOT
```

## 实验设计与结论边界

- 原方法核心复现覆盖 Emotion 每类 2／8 条、种子 42／43／44；不是论文所有任务和 20 次重复的完整复刻。
- QEvasion 少样本比较使用每类 8／32 条；全量分类头比较另行使用完整训练池。
- 源数据按访谈来源隔离；QNLI 按问题分组。训练、验证和测试的重复问答及来源重叠经过核验。
- 问答最长 256 tokens，优先保留问题和回答首尾。长回答可能损失中间证据。
- QNLI 10%／30%／100% 实验固定编码器，衡量目标分类头对标注的需求。
- 反事实诊断为 30 组 AI 辅助编辑样本，未经独立人工复核；无关替换中 2 例歧义样本不计正确率。诊断用于分析模型行为，不当作新官方金标。
- 类别描述在部分少样本条件下有效，但改进不普遍；保留负迁移、误判和随机种子波动。

## 参考与第三方材料

1. [Pauli et al., 2023. AncSetFit](https://aclanthology.org/2023.emnlp-main.692/)，[作者代码](https://github.com/AmaliePauli/AncSetfit)，固定提交 `74bc44450568e22165f78106090a7c9b626b124a`。
2. [Thomas et al., 2024. QEvasion](https://aclanthology.org/2024.findings-emnlp.300/)。
3. [Tunstall et al., 2022. SetFit](https://arxiv.org/abs/2209.11055)。
4. [Reimers & Gurevych, 2019. Sentence-BERT](https://aclanthology.org/D19-1410/)。

第三方源码、数据和模型保留各自的来源、归属与许可；作者参考代码的 Apache 2.0 许可证保存在其子目录。本仓库不为第三方材料重新授予许可。
