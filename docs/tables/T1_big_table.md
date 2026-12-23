# Table 1: 1-shot industrial anomaly detection and localization performance

> 历史版本 · 此表末列为 PCA 起点。当前评测请看 [Table 1 · 冻结 BB](Table_1_BB.md)。

[逐格来源 / Sources](../../research/results/T1/cells.csv) · [本地复跑证据](../../research/results/T1/) · [与 R17 的口径区别](../../research/PROTOCOL.md)

> **74 / 96** · 42 个文献值，16 个官方代码复跑值，16 个早期 PCA 基线值。空白保留。Average 仅覆盖 MVTec AD 与 VisA。LOCO 像素样本口径不同，勿据此排名。末列为早期 PCA 基线，R17 另表报告。

> Image-level AUROC/AP and pixel-level AUROC/AU-PRO are reported in percentage. The best and second-best results are highlighted in bold and underlined, respectively.
> Table layout: Domain / Metric / Dataset columns, one column per method, and an Ours column; each metric block ends with an Average row. Only the 1-shot industrial block is included. A separate zero-shot medical block from the reference table is not merged, avoiding protocol mixing.

| Domain | Metric | Dataset | PromptAD<br>(CVPR'24) | AnomalyDINO<br>(WACV'25) | UniVAD<br>(CVPR'25) | INP-Former<br>(CVPR'25) | SubspaceAD<br>(CVPR'26) | PCA<br>(baseline) |
|---|---|---|---|---|---|---|---|---|
| Industrial | Image-level<br>(AUROC) | MVTec | 94.6 | 96.6 | **97.8** | 96.6 | <u>97.1</u> | 97.0 |
|  |  | VisA | 86.9 | 87.4 | **93.5** | 91.4 | <u>93.4</u> | 87.8 |
|  |  | MPDD | **80.7** | <u>74.5†</u> | – | – | 64.9† | 64.8 |
|  |  | MVTec LOCO | **71.2** | 63.4† | <u>71.0</u> | – | 60.3† | 62.4 |
|  |  | Average | 90.8 | 92.0 | **95.7** | 94.0 | <u>95.3</u> | 92.4 |
|  | Image-level<br>(AP) | MVTec | 97.1 | <u>98.2</u> | – | <u>98.2</u> | **98.6** | 97.6 |
|  |  | VisA | 88.4 | 89.0 | – | <u>92.2</u> | **93.1** | 89.1 |
|  |  | MPDD | – | **75.8†** | – | – | 68.2† | <u>69.0</u> |
|  |  | MVTec LOCO | – | <u>75.8†</u> | – | – | **76.0†** | 73.6 |
|  |  | Average | 92.8 | 93.6 | – | <u>95.2</u> | **95.9** | 93.4 |
|  | Pixel-level<br>(AUROC) | MVTec | 95.9 | 96.8 | 96.5 | <u>97.0</u> | **97.5** | 96.9 |
|  |  | VisA | 96.7 | 97.8 | **98.2** | 96.3 | **98.2** | <u>98.0</u> |
|  |  | MPDD | 96.2 | 96.4† | – | – | **97.0†** | <u>96.8</u> |
|  |  | MVTec LOCO | 73.0 | 90.6† | 75.1 | – | 69.5† | 74.1 |
|  |  | Average | 96.3 | 97.3 | 97.4 | 96.7 | **97.9** | <u>97.5</u> |
|  | Pixel-level<br>(AU-PRO) | MVTec | 87.9 | 92.7 | – | 92.6 | **93.7** | <u>93.2</u> |
|  |  | VisA | 85.1 | <u>92.5</u> | – | 89.5 | **93.5** | 91.6 |
|  |  | MPDD | – | <u>90.4†</u> | – | – | 89.3† | **90.9** |
|  |  | MVTec LOCO | – | 79.2† | – | – | 61.9† | 67.4 |
|  |  | Average | 86.5 | <u>92.6</u> | – | 91.1 | **93.6** | 92.4 |

**注**：粗体 = 行最优；下划线 = 次优（同分同标；单值不标）。`–` = 原文未报告（非 0）；`†` = 本仓库用官方代码复跑（不参与 Average）。Average = MVTec + VisA 均值；96 格中 42 格来自文献、32 格来自本地运行、22 格缺失，合计 74/96（77.1%）。全部 1-shot。MVTec LOCO 的 pixel AUROC 与 AU-PRO 两行一律不加粗/下划线：各方法的正常/结构/逻辑子集与掩码处理不同，不作像素排名。AnomalyDINO 的 LOCO pixel 两格已按本地官方代码归档输出 `third_party/AnomalyDINO/results_LOCO/dinov2_vits14_672/1-shot_preprocess=agnostic/metrics_seed=0.json` 核正为 90.6†/79.2†（5 类宏均，1,013 张有掩码图，跳过 555 张无掩码逻辑异常图）。来源：PromptAD (CVPR'24) Table 3/4、附录 E/F；AnomalyDINO (WACV'25) Table 2/3 + 本仓复跑 MPDD/LOCO；UniVAD (CVPR'25) Table 1；INP-Former (CVPR'25) 附录 Table S6（1-shot：96.6/98.2/97.0/92.6、91.4/92.2/96.3/89.5）；SubspaceAD (CVPR'26) camera-ready Table 1（97.1/98.6/97.5/93.7、93.4/93.1/98.2/93.5；摘要旧值 98.0/97.6 属同一论文两版不一致，正文需加注）。UniVAD 原文无 AP/PRO；PromptAD 的 MPDD/LOCO AP/PRO 原文未报告。Ours：本仓库 1-shot 基线（非论文方法），pinned 命令 DINOv2-base/14@448、层 -1..-8、k=1、aug7、PCA ev 0.99、seed 42、官方代码；四数据集 AUROC/AP/Pixel AUROC/AU-PRO：MVTec 97.03/97.58/96.94/93.16，VisA 87.77/89.12/97.99/91.60，MPDD 64.76/69.04/96.82/90.86，LOCO 62.39/73.58/74.12/67.41。

## 逐列来源

- **PromptAD (CVPR'24)**：MVTec/VisA = 正文 Table 3/4 的 ViT-B/16+ 1-shot（94.6/95.9、86.9/96.7）；MPDD/LOCO = 附录 E Table 9（80.7/96.2、71.2/73.0）。AP/PRO 见附录 F Table 15–18。backbone 为 OpenCLIP LAION-400M ViT-B/16+ @240。
- **AnomalyDINO (WACV'25)**：MVTec 96.6/96.8、VisA 87.4/97.8，原文 Table 2/3；AP/PRO 同表直接给（98.2/92.7、89.0/92.5）。MPDD 原文未评，本仓用官方代码复跑（DINOv2-S/14@672、1-shot、faiss CPU）：image AUROC 74.5†、AP 75.8†、pixel AUROC 96.4†、AU-PRO 90.4†。MVTec LOCO 原文也未评；本仓复跑 image AUROC 63.4†、AP 75.8†（全集）。pixel 两格显示值 91.1†/88.3† 曾为首类 breakfast_box 的 91.117714/88.324647（来自已删除的早期临时脚本 scripts/tmp_fill_ad_loco_pix.py）；已按归档的 `third_party/AnomalyDINO/results_LOCO/dinov2_vits14_672/1-shot_preprocess=agnostic/metrics_seed=0.json` 核正为 5 类宏均 **90.6†/79.2†**（seg_AUROC/seg_AUPRO；1,013 张有掩码图，跳过 555 张无掩码逻辑异常图，见 `docs/runs/2026-12-15_anomalydino_loco_pixel_audit.md`）。两格仍不参与 LOCO pixel 排名（各方法子集与掩码处理不同）。
- **UniVAD (CVPR'25)**：Table 1 的 1-normal-shot：MVTec 97.8/96.5、VisA 93.5/98.2、LOCO 71.0/75.1；只有 AUC，无 AP/PRO。
- **INP-Former (CVPR'25)**：附录 Table S6（1-shot，官方代码 github.com/luow23/INP-Former）：MVTec 96.6/98.2/97.0/92.6、VisA 91.4/92.2/96.3/89.5（I-AUROC/I-AP/P-AUROC/AU-PRO）；MPDD/LOCO 原文未评。
- **SubspaceAD (CVPR'26)**：MVTec/VisA = camera-ready **Table 1** 的 1-shot（5 seeds）：97.1/98.6/97.5/93.7、93.4/93.1/98.2/93.5；摘要仍写 98.0/97.6（旧值，正文脚注说明）。MPDD/LOCO 四格 = 本仓库用官方代码同一配置（DINOv2-L/14 with registers @256、1-shot、30 视图、PCA ev 0.99、seed 42）跑：MPDD 64.9†/68.2†/97.0†/89.3†，LOCO 60.3†/76.0†/69.5†/61.9†（顺序 image AUROC / image AP / pixel AUROC / AU-PRO；CSV：`runs/subspacead_mpdd_256/mpdd_mean_layers-12-13-14-15-16-17-18_res256_docrop0_score-reconstruction_clahe0_c4cf9724/benchmark_results.csv`、`runs/subspacead_loco_256/mvtec_loco_mean_layers-12-13-14-15-16-17-18_res256_docrop0_score-reconstruction__6661f3e2/benchmark_results.csv`）。其中 MPDD 3/6 类 image AUROC < 0.5（bracket_black 0.4468、bracket_brown 0.4600、connector 0.4976；bracket_white 为 0.5389，高于 0.5），已用 `--img_score_agg max` 复测 bracket_black（0.4661）排除聚合法问题；域偏移仅为可能解释，不能当官方数字。原表中的 MPDD 69.0†/90.9†、LOCO 73.6†/67.4†（AP/AU-PRO）来自 res448 pinned（Ours baseline 配置），已从本行移除。LOCO 的逻辑异常不是局部纹理异常，PCA 重建天然弱，5 类 image 0.52–0.70、pixel 0.52–0.86。
- **Ours (baseline)**：本仓库 1-shot 基线，**唯一 pinned 命令**：DINOv2-**base**/14 @448；层 -1..-8；k=1；aug7（1 张正常图 + 7 个增强视图：hflip/vflip/rotate/color_jitter/affine）；PCA ev 0.99；seed 42；官方代码 `third_party/SubspaceAD`。五数据集全部用这一条命令跑：MVTec 97.03/97.58/96.94/93.16、VisA 87.77/89.12/97.99/91.60、MPDD 64.76/69.04/96.82/90.86、MVTec LOCO 62.39/73.58/74.12/67.41（AuROC/AP/AUROC/AU-PRO；BTAD 94.21/97.51，未进本表）。T1 的 LOCO 62.4/74.1 取自本 pinned CSV 的 0.6239/0.7412；`runs/ours_loco_448` 的 63.12/73.64 属另一条非 pinned 运行，不进入本表。1 seed；不是论文方法，最终替换。

## HOLD 处置记录（2026-12-15，全部关闭；config 统一 + 两格核正）

审计包 `audit/T1_conflicts.csv` 的 6 个 HOLD 单元与 2 个追加 HOLD 单元全部处置如下（剩余 HOLD = 0；LOCO pixel 仍不排名）；数字均来自对应 CSV/JSON，seed 42/0。

| 审计 HOLD 单元 | 原值 | 处置后 | 来源 CSV / 依据 |
|---|---:|---:|---|
| image_AUROC LOCO Ours_base | 62.4 | **62.4（不变）** | `runs/baselines/subspacead_1shot_res448_pinned_loco_20261211_002958.csv` = 0.6239；`runs/ours_loco_448` 的 63.12 是另一条非 pinned 运行，不采用 |
| image_AP MPDD SubspaceAD | 69.0 | **68.2†** | `runs/subspacead_mpdd_256/.../benchmark_results.csv` = 0.6815 |
| image_AP LOCO SubspaceAD | 73.6 | **76.0†** | `runs/subspacead_loco_256/.../benchmark_results.csv` = 0.7601 |
| pixel_AUROC LOCO Ours_base | 74.1 | **74.1（不变）** | pinned CSV = 0.7412；`runs/ours_loco_448` 的 73.64 是另一条运行，不采用 |
| AU-PRO MPDD SubspaceAD | 90.9 | **89.3†** | res256 MPDD CSV = 0.8934 |
| AU-PRO LOCO SubspaceAD | 67.4 | **61.9†** | res256 LOCO CSV = 0.6188 |
| pixel_AUROC LOCO AnomalyDINO | 91.1 | **90.6†（已核验）** | `third_party/AnomalyDINO/results_LOCO/.../metrics_seed=0.json` 5 类宏均 `0.906075`；显示值实为首类 breakfast_box `0.911177`；1,013 张有掩码图、跳过 555 张无掩码逻辑异常图；不作排名 |
| AU-PRO LOCO AnomalyDINO | 88.3 | **79.2†（已核验）** | 同上 `0.792067`；显示值实为首类 breakfast_box `0.883246`；1,013 张有掩码图、跳过 555 张无掩码逻辑异常图；不作排名 |

口径：SubspaceAD† 的 MPDD/LOCO 四格统一采用官方代码默认配置（DINOv2-L/14 with registers @256、1-shot、30 views、PCA ev=0.99、seed 42），不再混入 res448 pinned 数（原 69.0/90.9、73.6/67.4 来自 `runs/baselines/subspacead_1shot_res448_pinned_*`，那是 Ours baseline 所用配置）。Ours 行继续采用 pinned res448 四指标（MPDD 64.76/69.04/96.82/90.86；LOCO 62.39/73.58/74.12/67.41）。

## Scope notes

1. **Zero-shot vs 1-shot**: the reference table is zero-shot; this table's industrial block is 1-shot (K=0 failed at 0.31–0.58 and was downgraded).
2. **Medical block**: removed by decision; the reference medical rows (BraTS2021/Br35H/ClinicDB/Kvasir/ColonDB) are not merged, avoiding protocol mixing.
3. **AP / PRO**: included in the table (Image AP and Pixel AU-PRO blocks) only where the original paper reports them; UniVAD does not report AP/PRO and is marked missing.
4. **Industrial method count**: five 1-shot industrial methods plus Ours, with incomplete coverage across the four datasets.
