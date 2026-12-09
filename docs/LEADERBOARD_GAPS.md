# Leaderboard gaps

rows: 41

## coverage (cells with a number)

| dataset | image AUROC | pixel AUROC | AUPRO | rows present |
|---|---|---|---|---|
| MVTEC | 26 | 20 | 15 | 26 |
| VISA | 21 | 17 | 13 | 21 |
| BTAD | 24 | 25 | 0 | 25 |
| MPDD | 21 | 21 | 0 | 21 |

## rows per track

- 1shot: 2
- few: 8
- full: 9
- full-muad: 8
- mc: 4
- zero: 10

## protocol caveats (why some rows are not comparable)

1. **MUAD rows** (`track=full-muad`): multi-class unified training (Dinomaly CVPR25 App. Table A13).
   Numbers are 3-8 points above class-separated protocols on MVTec/VisA and are NOT directly comparable.
2. **MVTec saturation**: full-shot image AUROC clusters at 99.1-99.9; 1-shot at 97.5-98.1.
   Beating 70% of rows on MVTec image AUROC is therefore not evidence of a better method.
3. **MPDD class-separated full-shot rows are rare** in top venues; MPDD coverage here comes from
   MUAD rows plus zero-shot rows, so MPDD column mixes two protocols.
4. **AUPRO is sparse**: 30-55% of rows per dataset; any AUPRO claim must state how many rows were compared.
5. **backbone confound**: rows differ in backbone (WRN50 / ViT-S / ViT-B / CLIP). Our reproduction fixes ViT-S@448,
   so cross-backbone comparisons are confounded and are flagged in `note`.

## MPDD：四个下载源全部失败（2026-12-09 结案）

| 来源 | 结果 |
|---|---|
| 官方 GitHub `stepanje/MPDD` 的 OneDrive 链 | 重定向到 Google Drive，连接超时 |
| Zenodo 记录（S3 直链） | HTTP 403 |
| Kaggle `lephonghao/metal-parts-defect-detection-dataset-mpdd`（1.82 GB） | 需 Kaggle 凭据，匿名下载被拒 |
| HF `sehbeygi79/Anomaly-Detection-Datasets` 的 `sia_mpdd_anomaly_images.zip`（584,016,256 字节） | 下载成功，但**结构不符**：`sdas/<6 类>/rank*_N.jpg`，每类约 1 万张渲染图，无 train/test 划分、无掩码 → 不能用于 AUROC 评测 |

结论：MPDD 列在本表中保持空白，并在 `docs/leaderboard.csv` 顶部注释写明“official data unobtainable as of 2026-12-09 (4 sources tried)”。任何引用 MPDD 数字的行，只能来自论文原文，不能来自本机复现。
