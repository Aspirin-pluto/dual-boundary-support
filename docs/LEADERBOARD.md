# Image anomaly detection leaderboard

Numbers are the *official* ones reported by each paper (see `source_url` / `source_locator` in
`docs/leaderboard.csv`). Empty cell = the paper does not report that dataset/metric; it is never
imputed. Our own row is marked `(ours)`.


## 全监督/无监督（用该类全部正常图训练，逐类训练）

| method | venue | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| GLASS | ECCV 2024 | WideResNet-50 | 99.9 | 99.3 | 98.8 | 98.8 |  | 99.6 | 99.4 | https://arxiv.org/html/2407.09359v1 |
| SimpleNet | CVPR 2023 | WideResNet-50 | 99.6 | 98.1 | 97.1 | 98.2 |  |  |  |  |
| EfficientAD | WACV 2024 | EfficientNet-B5+PDN | 99.1 |  | 98.1 |  |  |  |  |  |
| PatchCore | CVPR 2022 | WideResNet-50 | 99.1 | 98.1 | 94.7 | 98.5 |  |  |  |  |
| DeSTSeg | CVPR 2023 | ResNet-18 | 98.6 |  |  |  |  |  |  |  |

## 多类单模型（一个模型覆盖全部类别）

| method | venue | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| INP-Former | CVPR 2025 | DINOv2 ViT-B/14 | 99.7 | 98.5 | 98.9 | 98.9 |  |  |  |  |
| Dinomaly | CVPR 2025 | DINOv2 ViT-B/14 | 99.6 | 98.4 | 98.7 | 98.7 |  |  |  |  |
| MambaAD | NeurIPS 2024 | ResNet-34 | 98.6 | 97.7 |  |  |  |  |  |  |

## 少样本 few-shot

| method | venue | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| UniVAD v2 | arXiv 2026 | frozen encoders | 98.1 | 96.4 | 93.8 | 98.2 |  |  |  |  |
| SubspaceAD | CVPR 2026 | DINOv2 | 98.0 | 97.6 | 93.3 | 98.3 |  |  |  |  |
| AnomalyDINO | WACV 2025 | DINOv2 | 96.6 |  |  |  |  |  |  |  |
| WinCLIP | CVPR 2023 | CLIP ViT-L/14@336 | 93.1 | 95.2 | 83.8 | 96.4 |  |  |  |  |

## 零样本 zero-shot

| method | venue | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|
| AnomalyVFM | CVPR 2026 | RADIO | 94.9 | 92.7 | 93.6 | 96.2 | 96.0 | 92.3 | 85.5 | 97.0 |
| DualAnchors | CVPR Findings 2026 | DINOv3 ViT-L/16 | 92.7 | 92.4 | 88.3 | 96.6 | 95.9 | 97.5 | 78.5 | 95.9 |
| CEAR | arXiv 2026 | MoonViT-SO-400M | 92.4 | 91.2 | 84.8 | 95.9 | 94.9 | 96.7 | 78.2 | 97.4 |
| VisualAD | CVPR 2026 | CLIP ViT-L/14@336 | 92.2 |  | 84.7 |  |  | 94.9 |  |  |
| WinCLIP | CVPR 2023 | CLIP ViT-L/14@336 | 91.8 | 85.1 | 78.1 | 79.6 | 68.2 | 72.6 | 61.4 | 71.2 |
| VisualAD | CVPR 2026 | DINOv2 ViT-L/14 | 90.1 |  |  |  |  | 88.2 |  |  |
| AdaCLIP | ECCV 2024 | CLIP ViT-L/14@336 | 89.2 | 88.7 | 85.8 | 95.5 | 88.6 | 92.1 | 76.0 | 96.1 |
| AnomalyCLIP | ICLR 2024 | CLIP ViT-L/14@336 |  |  |  |  |  |  |  |  |

## 与靶子的差距
（表里还没有我们自己的行，先占位再说差距。）
