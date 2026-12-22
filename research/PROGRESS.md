# 从局部借用到可靠升级

[总览](../README.md) · [逐轮结果和代码](ROUNDS.md) · [早期对比表](../docs/tables/T1_big_table.md) · [跨批验证](R181.md)

## 为什么同一个检测改动需要审核

单张正常图不能穷举光泽和材质变化。允许检测器从待测图借用相似纹理，可以降低一部分误报，也可能让重复缺陷互相解释。更换参考图后，受益和受损的位置都可能变化。我们把问题分成两步。先提出视觉改动，再用有限的人工标签判断哪些改动可以采用。交付时还要检查整条复检队列，否则一个批次内的改善可能被跨批错排抵消。

| 阶段 | 证据与限制 |
|---|---|
| R1–18 | [早期研究](RESULTS.md)中，限制供体重复有利于部分产品的定位。按供体数量匹配后，位置选择的优势仍不稳定。 |
| R19–76 | [同特征对照](results/upgrade/R42/analysis/summary.csv)分离主干差异和重建差异。[供体对照](results/upgrade/R52/analysis/summary.csv)检验同样的分数恢复量是否足以解释收益。使用真实掩码的归因实验仅用于事后诊断。 |
| R77–164 | [空间分块](results/upgrade/R100/analysis/summary.csv)在部分开发设置下同时改善识别和定位。[跨产品迁移](results/upgrade/R163/analysis/summary.csv)表明正常变化预测得更准，实际检测收益仍不稳定。 |
| R165–170 | [75 批审核](results/upgrade/R170/summary.csv)中，全标签可采用 25 批，预算内批准 13 批。Count、Hull、Exact 分别查询 1445、1318、1312 个标签。Exact 相比 Count 节约的 133 个标签中，Hull 已解释 127 个。 |
| R171–177 | [双路径检索](results/upgrade/R174/analysis/summary.csv)将结构匹配和异常测量分开。[多尺度替代](results/upgrade/R177/analysis/contrasts.csv)未稳定超过已有方案。这些结果来自反复观察的开发产品。 |
| R178–179 | [整列交付](results/upgrade/R179/queues/summary.csv)中，改变的 19 条队列直接拼分数有 7 条退步。Lift 和简单的 ScorePAVA 均为 0 条退步。 |
| R180 | [新产品](results/upgrade/R180/validation.csv)检验同一批数据上的审核与交付。独立批次上的效用另见 [R181](R181.md)。 |

## R180 的三本账

[铸造叶轮](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)和[同一数据源的两个视角](https://data.mendeley.com/datasets/2y6mcsyrpy/2)共 320 张评价图，其中 175 张有缺陷。每次仅用一张正常图，重复五次。不同参考下的重复测量共享测试图片。没有像素掩码，不能报告新产品定位收益。

**批内决策。** 冻结旧检测器 BB 和早期审核规则 R10。每批 32 张，初审最多查 24 张。Exact 对未查标签可能的取值做最坏情况检验，Factor 使用简化约束。两者在 [叶轮](results/upgrade/R180/audit/comparison/batches.csv)和[两个视角](results/upgrade/R180/audit/m2/comparison/batches.csv)的 10 批上选择完全相同的动作。全标注可采用 6 批，批准 4 批，漏批 2 批，误批 0 批。直接全换为 Near 会让 50 个批次与参考组合中的 21 个退步，审核后 9 个改善，0 个退步。保证范围限于该批、既定指标和已知标签正确的条件。

**整列交付。** Lift 按批准后的批内顺序重新合并各批，Slots 将获批批次的图片按新顺序放回原位置。两者均能在补查后证明 6 条改动队列的图像 AUROC 不下降。[查询账单](results/upgrade/R180/delivery/bill.csv)显示，Exact 加 Lift 花费 183 + 6 = 189 个标签，Factor 加 Slots 花费 185 + 0 = 185 个，Exact 加 Slots 仅需 183 个。初审和交付的成本需要分别计算。

**复检命中。** 每个产品和参考取约前 10%。BB、Lift、Slots 均命中 165 个名额，召回 165 / (175 × 5) = 18.86%。名额已全部命中，名单仍可变化。这里无法证明检出率提高，也无法证明复杂方法不可替代。

## 不依赖 GPU 的复核

在仓库根目录用 Python 3.11 运行 `python -B scripts/repro/verify_upgrade.py`。程序核对[清单](results/upgrade/manifest.csv)中按 LF 规范化的文件摘要、表格行数与 Python 语法，逐批汇总采用、错失、退步和标签成本，打印 R180 各组结果。清单中的行数不含列名。

[源码](../experiments/upgrade/)按原轮次保留。R178 和 R179 仅抽取无数据依赖的排序函数。其他文件含研究过程中的局部实现，部分依赖原运行目录和特征缓存。上述命令复核已发布的统计，不执行图像推理。版本间的产品集合、主干和误报积分区间存在差异，不能按轮号直接作性能曲线。
