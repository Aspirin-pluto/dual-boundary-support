# 评估协议与复核边界

[结果](RESULTS.md) · [研究路线](README.md) · [代码清单](../experiments/README.md)

## 复核路径

在仓库根目录运行 `python scripts/repro/verify_research.py`。需要 Python 3.11+，使用标准库。默认模式只读，若要重新生成[长表](results/summary.csv)可加 `--write`。

| 输入 | 检查内容 | 可解释范围 |
|---|---|---|
| [T1](results/T1/) | 96 个位置与缺失项，32 个本地数值和导出文件的舍入误差 | 42 个引用值只查来源字段 |
| [GLSF](results/glsf/) | 405 条配置记录，主对照 12 个宏均值 | 不含从原图重新提取特征 |
| [R10](results/R10/) | 26 批的查询数和批准数 | 成本比较，未重新运行每个审核动作 |
| R13–R18 每轮 `images.csv.gz` | 校验产品、查询序号、标签及完整性，重算 AUROC、AP、FPR90 | 400,320 条方法评分，含重复基线 |
| 每轮 `metrics.csv` 及分组 `summary.csv` | 比较 6,255 组指标，重算产品均值和最差参考 | 像素 AUROC、AUPRO 取自封存测量，未从全量掩码重算 |

早期边界研究另用 `python scripts/repro/make_tables.py --check` 校验表格。运行 `python scripts/repro/make_figures.py` 从冻结数据生成两幅 SVG。R11 独立保留[开发](results/R11/analysis/)和[复查](results/R11/confirm/analysis/)记录。

## 样本与独立性

[清单](results/cohorts.csv)按 `stage, product, role, i` 标识图像。`reference` 从 0 到 4，`query` 从 0 到 63。一次预测只使用一张正常参考。五次共享查询图，共 85 张参考、1,088 张查询、5,440 个参考与查询配对。文件名相对于各数据源，SHA-256 用于核查身份。标签只供评估。

| 组 | 类别 | 历史用途 |
|---|---|---|
| development | rice、can、chewinggum、macaroni1、fruit_jelly、sheet_metal、pcb3、transistor、pcb4、macaroni2 | R11 开发 |
| history | capsules、pcb2、pipe_fryum | R11 公式确定后的三类复查，此后反复使用 |
| transfer | fryum、bottle、hazelnut、screw | R14 比较前锁定方案，R15–R18 已看过结果 |

数据来自 MVTec AD、MVTec AD 2 和 VisA 的子集。正常与异常分层抽样，样本比例会影响 AP。R13 只有前两组。不同组分别汇报，五个参考共享的查询不能作为五份独立样本。后续新方法需要额外未参与开发的产品。

## R16–R17 从图块到整图

1. 对同一层的单位向量使用余弦距离。排除查询图块周围 5×5 区域。参考图候选始终可用。
2. 每次贪心选择一个同图供体后，去除它周围 5×5 的同图候选。最多选四个，与参考候选合并后取四个最小距离的均值。
3. 小模型的仅参考、自由借用、供体去重响应对齐后记作 $R,W,D$。完整检测器关闭借用和放宽借用的热图分别为 $B,F$。恢复比例和输出为

$$
p=\mathrm{clip}\left(\frac{D-W}{\max(R-W,10^{-7})},0,1\right),\qquad H=F+p\max(B-F,0).
$$

逐点有 $F \le H \le \max(B,F)$。这个界只保证回填幅度。真实缺陷与正常高分都可能得到回填。Mass 让整图使用同一个恢复比例，按可恢复量加权，使总恢复量一致。Shuffle 打乱位置后匹配预算。One 至多保留一个同图供体。详见[规则实现](../experiments/single_reference/R17/policy.py)。

4. 在 448×448 热图上读取最高 2,007 个像素响应，沿用原背景扣分，和原小模型整图分数取几何平均。R13、R14、R17 的 `re_*` 字段对应更新后的读出，`auc` 等固定读出字段用于隔离定位变化。R15 仅用轻量分支。R16、R18 的图像列为融合分数，定位只评小模型分支。

## 指标

- **整图 AUROC** 按正负样本成对排序，平分计半。**AP** 对各正样本阈值上的精度求平均。**FPR90** 在召回率至少为 90% 的最高阈值上统计正常图误报。
- **低误报 AUPRO** 使用原图像素映射与连通区域权重，对背景误报率 0–1% 积分。和采用其他积分范围的结果分列。
- 每类先平均 5 个参考，再对产品取等权均值。**最差参考**先在每类取五次 AUROC 最小值，再平均。
- 掩码参与的保留率、区域归因、事后读出和匹配诊断只解释现象。真实掩码不进入预测。协议限制也适用于后续扩展。

### 从代码到原图

[单参考实验目录](../experiments/single_reference/)保留实际计算和分析脚本。原图、完整掩码、模型权重、GPU 中间缓存与服务器部署配置需在独立环境准备。这里可直接复核已发布预测、运行小规模算法示例，无法只凭仓库重跑整套 RGB 推理。
