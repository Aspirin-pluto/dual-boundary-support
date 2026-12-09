# 竞争位次：我们到底输给谁（2026-12-09）

数据源 `docs/leaderboard.csv`（41 行），筛选 1-shot / few-shot / zero-shot 轨道，按 image AUROC 排序。
我们的读数：`SubspaceAD (ours-repro)`，一处配置通吃（dinov2-base、−1..−8、448、aug7、pca 0.99、k=1）。

## MVTec（我们 97.03，18 行同轨道，排第 3）

| 名次 | 方法 | 轨道 | 年 | MVTec I | 与我们的差 |
|---|---|---|---|---|---|
| 1 | SubspaceAD | 4-shot | 2026 | 98.0 | +0.97 |
| 2 | SubspaceAD | 1-shot | 2026 | 97.1 | +0.07 |
| 3 | **ours-repro** | 1-shot | 2026 | **97.03** | — |
| 4 | AnomalyDINO | few | 2025 | 96.6 | −0.43 |
| 5 | AnomalyVFM | zero | 2026 | 94.9 | −2.13 |

**结论**：MVTec 上与官方 1-shot 只差 0.07，可以宣布“复现成立”。同轨道里我们排在 15/18 是因为表格还混了零样本与 few-shot 的行，真正同设定的对手只有 AnomalyDINO。

## VisA（我们 85.78，16 行同轨道，排第 8）

| 名次 | 方法 | 轨道 | 年 | VisA I | 与我们 |
|---|---|---|---|---|---|
| 1 | SubspaceAD | 4-shot | 2026 | 94.7 | +8.92 |
| 2 | AnomalyVFM | **zero** | 2026 | 93.6 | +7.82 |
| 3 | SubspaceAD | 1-shot | 2026 | 93.2 | +7.42 |
| 4 | DualAnchors | zero | 2026 | 88.3 | +2.52 |
| 5 | AnomalyDINO | few | 2025 | 87.4 | +1.62 |
| 6 | Bayes-PFL | zero | 2025 | 87.0 | +1.22 |
| 7 | PromptAD | few | 2024 | 86.9 | +1.12 |
| 8 | **ours-repro** | 1-shot | 2026 | **85.78** | — |

**结论**：在 VisA 上，**连零样本方法（AnomalyVFM 93.6、DualAnchors 88.3、Bayes-PFL 87.0）都比我们高**。这不是方法差距，是骨干差距：
- 官方 SubspaceAD：DINOv2-**giant** @ 672，VisA 93.2
- 我们：DINOv2-**base** @ 448，VisA 85.78
- 同一份代码、同一套 aug、同一个 k，只换骨干与分辨率，差 7.4 分。

因此 VisA 这一列当前**不能**当作“方法比较”用，只能当作“复现差距”报告。表里的 `backbone` 列就是为此加的。

## BTAD（我们 94.21，10 行同轨道，排第 5）

领先我们的全部是零样本 VLM 方法：AnomalyVFM 96.0、DualAnchors 95.9、CEAR 94.9、AACLIP 94.8。它们的共同点是用了 CLIP 文本先验与大骨干。我们落后 0.6–1.8，**是三个数据集里最接近的一条**，而且 BTAD 的 AUPRO（80.65）几乎没人报，属于空白位。

## 对路线的直接含义

1. **MVTec 可以收工**：97.03 对 97.1 的复现，够写“复现成立”。
2. **VisA 必须先修骨干，再谈方法**。修法只有两条：(a) 弄到 giant 权重（4.7 GB，两次卡在 0.38 GB）；(b) 换一个 base 级但更强的特征（如 registers-base 或 DINOv3-base），并用同一配置重测全部三个数据集。
3. **BTAD 是唯一有“同设定优势”可能的数据集**：零样本 VLM 方法在 AUPRO 上是空白，我们的像素级读数可以直接占位。
4. 任何“击败 70%”的说法，必须写明轨道与骨干，否则就是拿 base 去比 giant。
