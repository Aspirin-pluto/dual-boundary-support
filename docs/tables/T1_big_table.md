# Table 1: 1-shot industrial and zero-shot medical anomaly detection and localization performance

> Image-level and pixel-level AUROC are reported in percentage. The best and second-best results are highlighted in bold and underlined, respectively.
> 表形对齐老师给的参考表：Domain / Metric / Dataset 三列 + 方法列 + Ours 列 + 每块 Average 行。差别：原表全部 zero-shot；本表工业块是 1-shot、医学块是 zero-shot，两块的协议不同，不能直接横比（见注）。

| Domain | Metric | Dataset | PromptAD<br>(CVPR'24) | AnomalyDINO<br>(WACV'25) | UniVAD<br>(CVPR'25) | PFSRN<br>(TASE'26) | SubspaceAD<br>(CVPR'26) | WinCLIP<br>(CVPR'23) | VAND<br>(CVPR'23) | AnomalyCLIP<br>(ICLR'24) | Ours<br>(baseline) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Industrial | Image-level<br>(AUROC) | MVTec | 94.6 | 96.6 | <u>97.8</u> | <u>97.8</u> | **98.0** | – | – | – | 97.0 |
| | | VisA | 86.9 | 87.4 | <u>93.5</u> | **96.0** | 93.3 | – | – | – | 87.8 |
| | | MPDD | <u>80.7</u> | – | – | **88.3** | 64.9† | – | – | – | 64.8 |
| | | MVTec LOCO | **71.2** | – | <u>71.0</u> | – | 60.3† | – | – | – | 62.4 |
| | | Average | 90.8 | 92.0 | <u>95.7</u> | **96.9** | <u>95.7</u> | – | – | – | 92.4 |
| Industrial | Pixel-level<br>(AUROC) | MVTec | 95.9 | 96.8 | 96.5 | – | **97.6** | – | – | – | <u>96.9</u> |
| | | VisA | 96.7 | 97.8 | <u>98.2</u> | – | **98.3** | – | – | – | 98.0 |
| | | MPDD | 96.2 | – | – | – | **97.0†** | – | – | – | <u>96.8</u> |
| | | MVTec LOCO | 73.0 | – | **75.1** | – | 69.5† | – | – | – | <u>74.1</u> |
| | | Average | 96.3 | 97.3 | <u>97.4</u> | – | **98.0** | – | – | – | 97.5 |
| Medical | Image-level<br>(AUROC) | BraTS2021 | – | – | – | – | – | 86.6 | <u>89.3</u> | **90.3** | – |
| | | Br35H | – | – | – | – | – | 80.5 | <u>93.1</u> | **94.6** | – |
| | | Average | – | – | – | – | – | 83.6 | <u>91.2</u> | **92.5** | – |
| Medical | Pixel-level<br>(AUROC) | ClinicDB | – | – | – | – | – | 51.2 | <u>80.5</u> | **82.9** | – |
| | | Kvasir | – | – | – | – | – | 69.7 | <u>75.0</u> | **78.9** | – |
| | | ColonDB | – | – | – | – | – | 70.3 | <u>78.4</u> | **81.9** | – |
| | | Average | – | – | – | – | – | 63.7 | <u>78.0</u> | **81.2** | – |

**注**：粗体 = 该行最优；下划线 = 次优（同分同标；只有一个报告值时不标）。`–` = 原文未报告/未评估（不是 0）。`†` = 本仓库用官方代码复跑（非原文数字），配置见下方来源。Average = 该块内已报告数据集均值；工业块 = MVTec + VisA（MPDD/LOCO 覆盖不足，不进均值）；医学块 image = BraTS2021 + Br35H、pixel = ClinicDB + Kvasir + ColonDB。**工业块为 1-shot、医学块为 zero-shot，两块协议不同，不可直接横比**。Domain 列在渲染时按块合并。

## 逐列来源

- **PromptAD (CVPR'24)**：MVTec/VisA = 正文 Table 3/4 的 ViT-B/16+ 1-shot（94.6/95.9、86.9/96.7）；MPDD/LOCO = 附录 E Table 9（80.7/96.2、71.2/73.0）。backbone 为 OpenCLIP LAION-400M ViT-B/16+ @240。
- **AnomalyDINO (WACV'25)**：MVTec 96.6/96.8、VisA 87.4/97.8，原文 Table 2/3。
- **UniVAD (CVPR'25)**：Table 1 的 1-normal-shot：MVTec 97.8/96.5、VisA 93.5/98.2、LOCO 71.0/75.1。
- **PFSRN (IEEE TASE 2026, vol.23, 5953–5967)**：image-only：MVTec 97.8、VisA 96.0、MPDD 88.3；pixel 在付费墙 Table II，未取到；backbone 未公开。
- **SubspaceAD (CVPR'26)**：MVTec/VisA = camera-ready 摘要 98.0/97.6、93.3/98.3；arXiv v3 正文仍写 97.1/97.5、93.2/98.2（两版不一致，本表取 camera-ready，正文加脚注）。MPDD 两格 = 本仓库用官方代码（L/14@256、1-shot、30 视图、PCA ev 0.99、seed 42）跑：image 64.9† / pixel 97.0†；其中 4/6 类 image AUROC < 0.5（bracket_black 0.4468、bracket_brown 0.4600、bracket_white 0.5389、connector 0.4976），已用 `--img_score_agg max` 复测（0.4661）排除聚合法问题，属 1-shot 下 MPDD test_good 的域偏移，不能当官方数字。MVTec LOCO 两格 = 同一官方代码（60.3† / 69.5†）：逻辑异常不是局部纹理异常，PCA 重建天然弱，5 类 image 0.52–0.70、pixel 0.52–0.86。
- **WinCLIP (CVPR'23) / VAND (CVPR'23) / AnomalyCLIP (ICLR'24)**：均取自 AnomalyCLIP (ICLR'24) Table 2（zero-shot 医学泛化表，VAND 在该表中为对照方法）；AnomalyCLIP 为 CLIP ViT-L/14@336；WinCLIP 为 ViT-B/16+@240；VAND 为 CLIP ViT-B/16+。
- **Ours (baseline)**：本仓库 1-shot 基线，**唯一 pinned 命令**：DINOv2-**base**/14 @448；层 -1..-8；k=1；aug7（1 张正常图 + 7 个增强视图：hflip/vflip/rotate/color_jitter/affine）；PCA ev 0.99；seed 42；官方代码 `third_party/SubspaceAD`。五数据集全部用这一条命令跑：MVTec 97.03/96.94、VisA 87.77/97.99、MPDD 64.76/96.82、MVTec LOCO 62.39/74.12（BTAD 94.21/97.51，未进本表）。1 seed；不是论文方法，最终替换。

## 与老师表格的差距（诚实清单）

1. **Zero-shot vs 1-shot**：老师表全部 zero-shot；本表工业块是 1-shot（K=0 实测失败 0.31–0.58，已降级），医学块是 zero-shot；两块协议不同，不是同一张榜。
2. **医学块方法数**：老师表 8 个方法；本表只放 3 个（WinCLIP/VAND/AnomalyCLIP），因为能用同一篇论文一张表统一取数、且都是 zero-shot 的只有这三个。MVFA-AD (CVPR'24) 在自建 leave-one-out 协议下报 BrainMRI 78.63/90.27、RESC 83.31/92.05，划分不同、不可直接比，未并入。
3. **AP / PRO**：原表 image 列是 AUROC/AP、pixel 列是 AUROC/PRO；本表因多数原文不报 AP/PRO，先每格只放 AUROC。
4. **工业块方法数**：本表 5 个 1-shot 工业方法 + Ours，因为 1-shot 工业方向能给出四个数据集数的就这几篇。
