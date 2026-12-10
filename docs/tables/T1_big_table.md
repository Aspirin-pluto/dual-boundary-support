# Table 1: 1-shot 工业异常检测对比（靶子）

> 协议：K=1（每类 1 张正常参考图）。指标：image-level AUROC / pixel-level AUROC。
> **粗体 = 该行最优，斜体 = 次优。** NR = 原论文未报告；— = 未跑/不可得；† = 转引自 SubspaceAD Table 1。
> Average = MVTec + VisA 均值（BTAD / Real-IAD 仅 Ours 首次报告，不进均值）。

| Dataset | Metric | PromptAD (CVPR'24) | AnomalyDINO (WACV'25) | UniVAD (CVPR'25) | PFSRN (TASE'26) | SubspaceAD (CVPR'26) | **Ours (this work)** |
|---|---|---|---|---|---|---|---|
| Backbone | | VV-CLIP | DINOv2-S @672 | SAM+RAM+CLIP | 未公开 | DINOv2-G @672 | ViT-S @448 |
| MVTec-AD | Image AUROC | 94.6 | 96.6 | *97.8* | *97.8* | **98.0** | 97.0 |
| | Pixel AUROC | 95.9 | *96.8*† | 96.5 | NR | **97.6** | 96.9 |
| VisA | Image AUROC | 86.9 | 87.4 | *93.5* | **96.0** | 93.3 | 88.5 |
| | Pixel AUROC | 96.7 | 97.8 | *98.2* | NR | **98.3** | 98.0 |
| BTAD | Image AUROC | NR | NR | NR | NR | NR | **92.4** |
| | Pixel AUROC | NR | NR | NR | NR | NR | — |
| Real-IAD | Image AUROC | NR | NR | NR | NR | NR | — |
| | Pixel AUROC | NR | NR | NR | NR | NR | — |
| **Average** | Image AUROC | 90.8 | 92.0 | *95.7* | **96.9** | *95.7* | 92.8 |
| | Pixel AUROC | 96.3 | 97.3 | 97.4 | — | **98.0** | *97.5* |

**读表（一句话）**：MVTec 顶点 SubspaceAD 98.0/97.6；VisA image 顶点 PFSRN 96.0；我们的 pixel 均值 97.5 已到第二，但 image 均值 92.8 落后顶点 4.1，差距主要在 VisA image（88.5 vs 96.0）。
