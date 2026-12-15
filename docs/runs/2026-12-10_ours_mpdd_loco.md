# Ours 1-shot 基线 · MPDD + LOCO（2026-12-10）

## 目的
补完 T1 表的 Ours 行：把 MPDD、LOCO 两格跑出来，与 SubspaceAD 同表对比。

## 配置（与 MVTec/VisA 的 Ours 行同一口径）
- 模型：DINOv2-**base**/14（`data/tools/dinov2-base`），分辨率 448。
- 协议：1-shot（每类 1 张正常支持图）、aug_count=7、层 -1..-8、PCA ev 0.99、seed 42；官方 `main.py`。
- 数据：`data/tools/datasets/mpdd_extract/mpdd`、`data/tools/datasets/loco_extract/MVTec-LOCO`。
- 环境：dbnd python（torch 2.14.1+cu126，RTX 4060 8GB）；`PYTHONPATH=data\tools\pylibs;external\SubspaceAD\src`。

## MPDD（6 类）
| 类别 | Image AUROC | Pixel AUROC |
|---|---|---|
| bracket_black | 0.4335 | 0.9643 |
| bracket_brown | 0.5566 | 0.9451 |
| bracket_white | 0.5667 | 0.9924 |
| connector | 0.3762 | 0.9547 |
| metal_plate | 0.9940 | 0.9580 |
| tubes | 0.9629 | 0.9936 |
| **Average** | **0.6483** | **0.9680** |

## MVTec LOCO（5 类）
| 类别 | Image AUROC | Pixel AUROC |
|---|---|---|
| breakfast_box | 0.6615 | 0.8643 |
| juice_bottle | 0.4994 | 0.8706 |
| pushpins | 0.6180 | 0.5872 |
| screw_bag | 0.7179 | 0.6395 |
| splicing_connectors | 0.6594 | 0.7203 |
| **Average** | **0.6312** | **0.7364** |

## 判定
- MPDD：Ours 64.8/96.8 ≈ SubspaceAD 64.9/97.0，平手；两者 image 都被域偏移压到 ~0.65。
- LOCO：Ours 63.1/73.6 vs SubspaceAD 60.3/69.5，**同家族里 base@448+aug7 明显好于 L@256+aug30**（图级 +2.8、像素 +4.2）。
- 与文献最强（UniVAD 71.0/75.1、PromptAD 71.2/73.0）比：image 仍低约 8 分，pixel 与 PromptAD 持平、低于 UniVAD。
- 结论：LOCO 上“Ours 基线 > SubspaceAD”成立；但这不是本方法的增益，只是骨干/分辨率/增强口径差异，不能当方法贡献。

## 口径说明（2026-12-15）

- 本页数字来自早期运行 `runs/ours_mpdd_448` / `runs/ours_loco_448`（MPDD 64.83/96.80，LOCO 63.12/73.64），**不进入 T1**。
- T1 的 Ours 行统一采用 pinned 复跑 CSV：`runs/baselines/subspacead_1shot_res448_pinned_mpdd_20261211_002135.csv`（64.76/69.04/96.82/90.86）与 `runs/baselines/subspacead_1shot_res448_pinned_loco_20261211_002958.csv`（62.39/73.58/74.12/67.41）。表中 LOCO 的 62.4 / 74.1 取后者。
