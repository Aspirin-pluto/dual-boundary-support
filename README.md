# 单参考工业异常检测与可靠升级决策

**One-shot industrial anomaly detection and reliable detector upgrades**

[![Research checks](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml) · [English](README.en.md) · [BB 大表](docs/tables/Table_1_BB.md) · [实验路线](research/README.md) · [复核指南](research/PROTOCOL.md) · [代码入口](experiments/README.md)

一张正常参考图很难覆盖所有正常纹理。待测图中的重复结构能补足这些变化，但相邻的划痕也可能互相“作证”。**怎样利用同图信息，同时保留真实缺陷的响应？**

本仓库从等预算的边界支持实验出发，记录全局与局部子空间、同图借用、整图读出和低成本审核的探索。名称沿用最早的双侧边界实验。当前研究关注一个实际决策。更换视觉检测器后，怎样用有限的人工标签判断哪些改动值得采用，最终能否在相同复检预算下多检出缺陷？

## 当前进展 · R195

**视觉检测**采用冻结的分块检测器 BB。**升级审核**保留 R10。两项工作共用一个检验标准，在固定复检名额下是否多找到缺陷，增加名额后又有多少收益仅由额外人工解释。

| 研究问题 | 本次证据 | 数据与代码 |
|---|---|---|
| [R195 · BB 在四个数据集上表现如何？](research/R195.md) | 38 类、5,913 张测试图，每类 5 次单参考。全量评测进行中，完整数据集才报分。 | [在线表](docs/tables/Table_1_BB.md) · [PDF](docs/tables/Table_1_BB.pdf) · [Excel](docs/tables/Table_1_BB.xlsx) · [实现](experiments/benchmark/R195/) |
| [R194 · 为什么定位到了还会漏检？](research/R194.md) | 100 对开发错例中，78 张漏检图的高响应区覆盖至少一半真实缺陷。局部覆盖不能保证整图排在前面。 | [逐对观察](research/results/R194/pairs.csv) · [逐图打分与排名](research/results/R194/scores.csv) |
| [R187–193 · 省下的审核能换来多少检出？](research/R187-R193.md) | 89 批保持原裁决，少查 82/1,586 张。固定复检名额时两项改动都无净增。新一批 C 的 448 张图片尚未验收。 | [逐轮记录](research/results/R187-R193/) · [算法](experiments/decision/R187-R193/) |
| [R181 · 晚批云杉板面验证](research/R181.md) | 64 张板面中 2 张不合格。BB 与审核后方案均只命中 1/35 个复检位置。 | [云杉单列表](research/results/transfer/wood_validation.csv) |

BB 大表只对 MVTec AD 和 VisA 取平均。历史开发样本、MPDD 和 LOCO 不参与这个平均。已用于开发的公开数据复测与下一批独立验证分开报告。

## 从异常分数到升级决定

| 证据 | 结果 | 如何解读 |
|---|---|---|
| [同一评测批](research/PROGRESS.md) | 历史 75 批批准 13 项升级，精确审核查 1,312 张，计数对照查 1,445 张 | 与更强的连续松弛只差 6 张 |
| [未参与审核的零件](research/R181.md) | 448 张新图，原 5 项批准中仅 1 项继续达标 | 固定复检名额没有多检出 |
| [用审核答案优化队列](research/R182-R185.md) | 30 条改动队列中 26 条的保底净纠正量超过逐列最好的简单方法 | 收益主要在已查图片，不能外推为未来检出率 |
| [分离构造](experiments/decision/THEOREM.md) | 两套答案、70 种合法交织，固定排法至少在一套答案下少保证 64 对 | 定理的比较对象是不读取答案值的排法 |

[审核和交付算法](experiments/decision/) · [匿名实证表](research/results/decision/) · [独立复算](scripts/repro/verify_decision.py)

[Valeo 低误报定位复算 R186](research/R181.md#valeo-的像素定位复算--r186) · [可核对数据](research/results/transfer/localization.csv)

## 新产品审核与复检 · R180

三组真实产品图像，每组各做五次独立的单参考预测。表中为整图 AUROC，单位为百分数。BB 是旧检测器，Lift 按审核结果合并队列，Slots 在原位置重排。

| 产品或视角 | 图片 | BB | Lift | Slots | 三者各自复检命中 / 名额 |
|---|---:|---:|---:|---:|---:|
| 铸造叶轮 | 128 | 87.482 | 88.075 | 88.121 | 65 / 65 |
| 头部 | 96 | 86.440 | 87.425 | 87.747 | 50 / 50 |
| 螺纹 | 96 | 85.176 | 85.176 | 85.176 | 50 / 50 |

**两组排序改善，固定名额下没有多检出缺陷。** 10 批中批准 4 批，按全标签回看漏批 2 批、误批 0 批。简化方案也得到了相同的采用动作。运行 `python -B scripts/repro/verify_upgrade.py` 可复算[逐批记录与审核开销](research/PROGRESS.md)。

## R17–18 历史对照

**限制重复供体有助于定位，整图收益仍不稳定。** R17 在 17 个已观察类别中，有 13 类的低误报定位提高，7 类同时提高定位和整图 AUROC。与逐图恢复相同分数总量的 Mass 比较，位置选择带来的额外收益较小。R18 按供体数量匹配后，三个产品组的定位差值区间都跨过零。

| R17 相对 SmallBoth，单位为百分点 | 整图 AUROC | AUPRO 0–1% | 最差参考 AUROC | 相对 Mass 的 AUPRO |
|:--|--:|--:|--:|--:|
| 开发 10 类 | −0.22 | +0.63 | −0.12 | +0.27 |
| 历史复查 3 类 | +0.02 | +0.22 | −0.10 | +0.13 |
| 迁移复查 4 类 | +0.96 | +2.34 | +1.40 | +0.20 |

按未舍入值求差。每类 64 张待测图，共享 5 套独立的单参考设置。后四类从 R14 起已被观察。三组分开报告。冻结的 Guard 在迁移组仍达到 93.81 整图 AUROC 和 56.31 AUPRO，高于 R17 Dedup 的 92.93 和 53.96。

[完整指标与不确定性](research/RESULTS.md) · [逐类对照](research/rounds/R17.md) · [R18 反证](research/rounds/R18.md) · [214 行方法汇总 CSV](research/results/summary.csv)

![17 类上的整图、定位与参考变化](research/figures/changes.png)

## 从哪里开始

| 想查的问题 | 研究记录 | 原始依据或实现 |
|:--|:--|:--|
| 和已有方法如何比较？ | [当前 BB 大表](docs/tables/Table_1_BB.md) · [历史 PCA 起点](docs/tables/T1_big_table.md) | [五种对照的指标原名及出处](research/results/R195/sources.csv) |
| 如何查找之前的研究？ | [研究进展与证据边界](research/PROGRESS.md) · [跨批验证](research/R181.md) | [R19–180 逐轮数据及源码](research/ROUNDS.md) · [复算脚本](scripts/repro/verify_upgrade.py) |
| 为什么放弃合成边界支持？ | [双侧边界研究](docs/boundary-study.md) · [阶段报告 PDF](docs/report_stage2.pdf) | [自动生成的表格](docs/TABLES.md) · [冻结 JSON](docs/runs/) |
| 全局与局部信息各贡献多少？ | [27 类、3 个种子的对照](research/RESULTS.md#glsf) | [逐项结果](research/results/glsf/seed_category.csv) · [代码](experiments/local_subspace/) |
| 图像排名与定位为何背离？ | [R11 开发实验](research/rounds/R11-development.md) · [三类复查](research/rounds/R11-replication.md) | [SmallBoth](experiments/single_reference/R11/smallboth.py) |
| 供体去重能否保住缺陷？ | [R13–R18 路线与失败案例](research/README.md) | [NumPy 示例](src/single_reference.py) · [GPU 实验](experiments/single_reference/R17/) |
| 如何减少判断新方法的成本？ | [R9–R10 审核实验](research/REVIEW.md) | [26 批结果](research/results/R10/lots.csv) · [审核代码](experiments/review/) |

T1 收录 42 个文献值、16 个官方代码复跑值和 16 个早期 PCA 基线值。22 个缺失项保留为空。**T1 的 PCA 列与 R17 使用不同协议**，两表分别解读。

## 在本机复核

Python 3.11+ 可检查公开的成绩与汇总。以下命令使用标准库，克隆后无需下载数据和权重。

```bash
git clone https://github.com/Aspirin-pluto/dual-boundary-support.git
cd dual-boundary-support
python scripts/repro/verify_r195.py
python experiments/review/R194/verify.py
python scripts/repro/verify_r187_r193.py
python scripts/repro/verify_research.py
python scripts/repro/make_tables.py --check
python scripts/repro/make_figures.py
```

安装 NumPy 后，可以在合成特征上运行供体选择与回填示例，观察等量对照怎样保持相同的恢复总量。

```bash
python -m pip install numpy
python -m src.single_reference
python -m unittest discover -s tests -p "test_research*.py"
```

脚本检查 400,320 条方法评分和 6,255 组逐参考结果。其中有重复使用的查询和基线。像素指标由冻结测量值聚合。完整图像推理另需原始数据、权重和缓存，详见[复现范围与数据清单](research/PROTOCOL.md)。

## 引用与使用

引用请注明具体提交、实验轮次和评估口径，见 [CITATION.cff](CITATION.cff)。本仓原创代码使用 [MIT 许可](LICENSE)。外部实现和数据集沿用各自许可，参见[来源说明](experiments/README.md)。
