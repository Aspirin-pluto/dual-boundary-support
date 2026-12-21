# 单张正常参考下的工业缺陷检测

**One-shot industrial anomaly detection · Reliable local reconstruction**

[![Research checks](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml) · [English](README.en.md) · [主对比表 T1](docs/tables/T1_big_table.md) · [实验路线](research/README.md) · [最新结果](research/RESULTS.md) · [复核指南](research/PROTOCOL.md) · [代码入口](experiments/README.md)

一张正常参考图很难覆盖所有正常纹理。待测图中的重复结构能补足这些变化，但相邻的划痕也可能互相“作证”。**怎样利用同图信息，同时保留真实缺陷的响应？**

本仓库从等预算的边界支持实验出发，记录全局与局部子空间、同图借用、整图读出和低成本审核的探索。名称沿用最早的双侧边界实验。当前研究进行到 **R18**。

## 主要发现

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
| 和已有方法如何比较？ | [T1 四数据集、六方法、四指标](docs/tables/T1_big_table.md) | [96 个单元格逐项来源](research/results/T1/cells.csv) |
| 为什么放弃合成边界支持？ | [双侧边界研究](docs/boundary-study.md) · [阶段报告 PDF](docs/report_stage2.pdf) | [自动生成的表格](docs/TABLES.md) · [冻结 JSON](docs/runs/) |
| 全局与局部信息各贡献多少？ | [27 类、3 个种子的对照](research/RESULTS.md#glsf) | [逐项结果](research/results/glsf/seed_category.csv) · [代码](experiments/local_subspace/) |
| 图像排名与定位为何背离？ | [R11 开发实验](research/rounds/R11-development.md) · [三类复查](research/rounds/R11-replication.md) | [SmallBoth](experiments/single_reference/R11/smallboth.py) |
| 供体去重能否保住缺陷？ | [R13–R18 路线与失败案例](research/README.md) | [NumPy 示例](src/single_reference.py) · [GPU 实验](experiments/single_reference/R17/) |
| 如何减少判断新方法的成本？ | [R9–R10 审核实验](research/REVIEW.md) | [26 批结果](research/results/R10/lots.csv) · [审核代码](experiments/review/) |

T1 收录 42 个文献值、16 个官方代码复跑值和 16 个早期 PCA 基线值。22 个缺失项保留为空。**T1 的 PCA 列与 R17 使用不同协议**，两表分别解读。

## 在本机复核

Python 3.11+ 即可复算已发布的整图指标。下列三条命令只使用标准库，不下载数据和权重。

```bash
git clone https://github.com/Aspirin-pluto/dual-boundary-support.git
cd dual-boundary-support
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
