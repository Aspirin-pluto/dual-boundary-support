# Table 1: 1-shot 工业异常检测对比（靶子）

> 协议：K=1（每类 1 张正常参考图），image-level AUROC / pixel-level AUROC。
> **粗体 = 该列最优，下划线 = 次优；仅在该列 ≥2 个报告值时标注**（单值不标，避免“唯一报告”被误读为最优）。
> `–` = 原文未报告/未评估（**不是 0**）。
> Average = MVTec + VisA 两数据集均值（MPDD/LOCO 覆盖不足，不进均值）。
> Ours† = 我们自己的 1-shot **基线占位**（ViT-S/14 @448、7 视图、1 seed），不是论文方法；最终表会换成本文方法。

| Dataset | Metric | PromptAD (CVPR'24) | AnomalyDINO (WACV'25) | UniVAD (CVPR'25) | PFSRN (TASE'26) | SubspaceAD (CVPR'26) | Ours† (1-shot baseline) |
|---|---|---|---|---|---|---|---|
| Backbone | | VV-CLIP (ViT-B/16+ @240) | DINOv2-S @672 | SAM+RAM+CLIP | 未公开 | DINOv2-G @672 | ViT-S/14 @448 |
| MVTec-AD | Image AUROC | 94.6 | 96.6 | <u>97.8</u> | <u>97.8</u> | **98.0** | 97.0 |
| | Pixel AUROC | 95.9 | 96.8 | 96.5 | – | **97.6** | <u>96.9</u> |
| VisA | Image AUROC | 86.9 | 87.4 | <u>93.5</u> | **96.0** | 93.3 | 88.5 |
| | Pixel AUROC | 96.7 | 97.8 | <u>98.2</u> | – | **98.3** | 98.0 |
| MPDD | Image AUROC | <u>80.7</u> | – | – | **88.3** | – | – |
| | Pixel AUROC | 96.2 | – | – | – | – | – |
| MVTec LOCO | Image AUROC | **71.2** | – | <u>71.0</u> | – | – | – |
| | Pixel AUROC | <u>73.0</u> | – | **75.1** | – | – | – |
| **Average** | Image AUROC | 90.8 | 92.0 | <u>95.7</u> | **96.9** | <u>95.7</u> | 92.8 |
| | Pixel AUROC | 96.3 | 97.3 | 97.4 | – | **98.0** | <u>97.5</u> |

**读表（一句话）**：MVTec 顶点 SubspaceAD 98.0/97.6；VisA image 顶点 PFSRN 96.0；Ours† 的 pixel 均值 97.5 已到第二，但 image 均值 92.8 落后顶点 4.1，差距主要在 VisA image（88.5 vs 96.0）。MPDD/LOCO 只有 2 篇 1-shot 报告，是“扩展列”，不是主战场。

## 逐列来源

- **PromptAD (CVPR'24)**：MVTec/VisA = 正文 Table 3/4 的 ViT-B/16+ 1-shot（94.6/95.9、86.9/96.7）；MPDD/LOCO = 附录 E Table 9（80.7/96.2、71.2/73.0）。backbone 为 OpenCLIP LAION-400M ViT-B/16+ @240。
- **AnomalyDINO (WACV'25)**：MVTec 96.6/96.8、VisA 87.4/97.8，原文 Table 2/3（非转引）。
- **UniVAD (CVPR'25)**：Table 1 的 1-normal-shot：MVTec 97.8/96.5、VisA 93.5/98.2、LOCO 71.0/75.1。
- **PFSRN (IEEE TASE 2026, vol.23, 5953–5967)**：摘要/正文 image-only：MVTec 97.8、VisA 96.0、MPDD 88.3；pixel 在付费墙 Table II，未取到；backbone 未公开。
- **SubspaceAD (CVPR'26)**：camera-ready 摘要 98.0/97.6、93.3/98.3；arXiv v3 正文仍写 97.1/97.5、93.2/98.2（两版不一致，本表取 camera-ready，并在正文注明）。
- **Ours†**：本仓库 1-shot 基线（ViT-S/14 @448、7 视图、1 seed）；MVTec/VisA 已跑，MPDD/LOCO 未跑。

## 说明

- **NR 处理**：MPDD/LOCO 的 `–` 是原文确实没报，不是漏填。可补的只有 PatchCore / WinCLIP+（PromptAD 附录同协议复现：MPDD 59.2/78.5、LOCO 64.9/70.3；WinCLIP+ MPDD 68.2/92.6、LOCO 68.0/71.2），但属第三方复现且 WinCLIP+ 是 zero-shot 方法，进主表会混 protocol——只作脚注，不进主表。
- **AP/PRO 缺口**：老师参考表同时报 image AUROC/AP 与 pixel AUROC/PRO；这 6 篇里只有 PromptAD 附录给 AUPR、其余只报 AUROC，故本表先统一 AUROC，AP/PRO 单列一事待定。
- **待办**：PFSRN 的 pixel 数（付费墙）、SubspaceAD 正文与摘要不一致的处理（正文加脚注）、Ours 最终行替换。
