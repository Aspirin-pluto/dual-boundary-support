# Table 1: 1-shot anomaly detection and localization performance on industrial datasets

> Image-level and pixel-level AUROC are reported in percentage. The best and second-best results are highlighted in bold and underlined, respectively.
> 表形对齐老师给的参考表：Domain / Metric / Dataset 三列 + 方法列 + Ours 列 + 每块 Average 行。差别：原表是 zero-shot 且含医学；本表是 1-shot 且只含工业；原表每格是 AUROC/AP 或 AUROC/PRO，本表因多数原文不报 AP/PRO，先每格一个 AUROC。

| Domain | Metric | Dataset | PromptAD<br>(CVPR'24) | AnomalyDINO<br>(WACV'25) | UniVAD<br>(CVPR'25) | PFSRN<br>(TASE'26) | SubspaceAD<br>(CVPR'26) | Ours<br>(baseline) |
|---|---|---|---|---|---|---|---|---|
| Industrial | Image-level<br>(AUROC) | MVTec | 94.6 | 96.6 | <u>97.8</u> | <u>97.8</u> | **98.0** | 97.0 |
| | | VisA | 86.9 | 87.4 | <u>93.5</u> | **96.0** | 93.3 | 88.5 |
| | | MPDD | <u>80.7</u> | – | – | **88.3** | – | – |
| | | MVTec LOCO | **71.2** | – | <u>71.0</u> | – | – | – |
| | | Average | 90.8 | 92.0 | <u>95.7</u> | **96.9** | <u>95.7</u> | 92.8 |
| Industrial | Pixel-level<br>(AUROC) | MVTec | 95.9 | 96.8 | 96.5 | – | **97.6** | <u>96.9</u> |
| | | VisA | 96.7 | 97.8 | <u>98.2</u> | – | **98.3** | 98.0 |
| | | MPDD | 96.2 | – | – | – | – | – |
| | | MVTec LOCO | <u>73.0</u> | – | **75.1** | – | – | – |
| | | Average | 96.3 | 97.3 | 97.4 | – | **98.0** | <u>97.5</u> |

**注**：粗体 = 该行最优；下划线 = 次优（同分同标；只有一个报告值时不标）。`–` = 原文未报告/未评估（不是 0）。Average = MVTec + VisA 两数据集均值（MPDD/LOCO 覆盖不足，不进均值）。Domain 列在渲染时按块合并。

## 逐列来源

- **PromptAD (CVPR'24)**：MVTec/VisA = 正文 Table 3/4 的 ViT-B/16+ 1-shot（94.6/95.9、86.9/96.7）；MPDD/LOCO = 附录 E Table 9（80.7/96.2、71.2/73.0）。backbone 为 OpenCLIP LAION-400M ViT-B/16+ @240。
- **AnomalyDINO (WACV'25)**：MVTec 96.6/96.8、VisA 87.4/97.8，原文 Table 2/3。
- **UniVAD (CVPR'25)**：Table 1 的 1-normal-shot：MVTec 97.8/96.5、VisA 93.5/98.2、LOCO 71.0/75.1。
- **PFSRN (IEEE TASE 2026, vol.23, 5953–5967)**：image-only：MVTec 97.8、VisA 96.0、MPDD 88.3；pixel 在付费墙 Table II，未取到；backbone 未公开。
- **SubspaceAD (CVPR'26)**：camera-ready 摘要 98.0/97.6、93.3/98.3；arXiv v3 正文仍写 97.1/97.5、93.2/98.2（两版不一致，本表取 camera-ready，正文加脚注）。
- **Ours (baseline)**：本仓库 1-shot 基线（ViT-S/14 @448、7 视图、1 seed）；MVTec/VisA 已跑，MPDD/LOCO 未跑；最终替换为本文方法。

## 与老师表格的差距（诚实清单）

1. **Zero-shot vs 1-shot**：老师表是 zero-shot；我们做的是 1-shot（K=0 实测失败 0.31–0.58，已降级为 1-shot），赛道不同，不是同一张榜。
2. **医学块**：未加（原因：5 篇工业方法都不报医学；医学块是另一套方法 + 另一套协议，强行拼表会混 protocol）。
3. **AP / PRO**：原表 image 列是 AUROC/AP、pixel 列是 AUROC/PRO；这 6 篇里只有 PromptAD 附录报 AUPR，其余只报 AUROC，故本表先只放 AUROC。
4. **方法数量**：原表 9 个方法（含 zero-shot 系）；本表 5 个 1-shot 工业方法 + Ours，因为 1-shot 工业方向能给出四个数据集数的就这几篇。
