# Image anomaly detection leaderboard

Numbers are the *official* ones reported by each paper (see `source_url` / `source_locator` in
`docs/leaderboard.csv`). Empty cell = the paper does not report that dataset/metric; it is never
imputed. Our own row is marked `(ours)`.


## 全监督/无监督（用该类全部正常图训练，逐类训练）

| method | venue | shot | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GLASS | ECCV 2024 | all | WideResNet-50 | 99.9 | 99.3 | 98.8 | 98.8 |  |  | 100.0 | 98.9 |
| SimpleNet | CVPR 2023 | all | WideResNet-50 | 99.5 | 98.1 | 97.1 | 98.2 |  |  | 98.8 | 98.0 |
| EfficientAD | WACV 2024 | all | EfficientNet-B5+PDN | 99.1 |  | 98.1 |  |  |  |  |  |
| DeSTSeg | CVPR 2023 | all | ResNet-18 | 98.6 |  |  |  |  |  |  |  |
| CFA | CVPR 2022 | all | WideResNet-50 |  |  |  |  | 94.20 | 96.83 |  |  |
| FastFlow | CVPR 2022 | all | WideResNet-50 |  |  |  |  | 90.97 | 96.33 |  |  |
| PatchCore | CVPR 2022 | all | WideResNet-50 |  |  |  |  | 92.68 | 97.35 |  |  |
| RD | CVPR 2022 | all | WideResNet-50 |  |  |  |  | 94.30 | 97.67 |  |  |
| RD++ | CVPR 2023 | all | WideResNet-50 |  |  |  |  | 95.63 | 97.43 |  |  |

## 多类单模型（一个模型覆盖全部类别）

| method | venue | shot | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| INP-Former | CVPR 2025 | mc | DINOv2 ViT-B/14 | 99.7 | 98.5 | 98.9 | 98.9 |  |  |  |  |
| Dinomaly | CVPR 2025 | mc | DINOv2 ViT-B/14 | 99.6 | 98.4 | 98.7 | 98.7 | 95.4 | 97.9 | 97.3 | 99.1 |
| MambaAD | NeurIPS 2024 | mc | ResNet-34 | 98.6 | 97.7 |  |  |  |  |  |  |
| HVQ-Trans | NeurIPS 2023 |  | HVQ |  |  |  |  | 90.9 | 96.7 | 86.5 | 96.9 |

## 少样本 few-shot

| method | venue | shot | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| UniVAD v2 | arXiv 2026 | 1 | frozen encoders | 98.1 | 96.4 | 93.8 | 98.2 |  |  |  |  |
| SubspaceAD | CVPR 2026 | 4 | DINOv2 ViT-L/14 @672 | 98.0 | 97.9 | 94.7 | 98.4 |  |  |  |  |
| SubspaceAD | CVPR 2026 | 1 | DINOv2 ViT-L/14 @672 | 97.1 | 97.5 | 93.2 | 98.2 |  |  |  |  |
| AnomalyDINO | WACV 2025 | 1 | DINOv2 ViT-S/14 | 96.6 | 96.8 | 87.4 | 97.8 |  |  |  |  |
| PromptAD | CVPR 2024 | 1 | ViT-L/14 CLIP | 94.6 | 95.9 | 86.9 | 96.7 |  |  |  |  |
| IIPAD | arXiv 2024 | 1 | ViT-L/14 CLIP | 94.2 | 96.4 | 85.4 | 96.9 |  |  |  |  |
| WinCLIP | CVPR 2023 | 1 | ViT-L/14 CLIP | 93.1 | 95.2 | 83.8 | 96.4 |  |  |  |  |
| PatchCore | CVPR 2022 | 1 | WideResNet-50 | 83.4 | 92.0 | 79.9 | 95.4 |  |  |  |  |

## 单样本 1-shot

| method | venue | shot | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SubspaceAD + official aug x7 (ours-repro) | ours-repro 2026 | 1 | DINOv2 ViT-S/14 @448, layers -2..-8 | 96.06 | 97.03 |  |  |  |  |  |  |
| SubspaceAD + 8 fixed views (ours-repro) | ours-repro 2026 | 8 | DINOv2 ViT-S/14 @448, layers -2..-8 | 94.77 | 96.72 |  |  |  |  |  |  |
| SubspaceAD (our repro, ViT-S/448) | ours 2026 | 1 | DINOv2 ViT-S/14 | 94.5 | 96.8 |  |  |  |  |  |  |
| ours (supports on official base) | ours 2026 | 1 | DINOv2 ViT-S/14 | 94.40 | 96.82 |  |  |  |  |  |  |
| ours: 1-shot memory + reference augmentation | ours 2026 | 1 | DINOv2 ViT-S/14 @448 | 93.82 | 95.31 |  |  |  |  |  |  |
| ours (memory readout) | ours 2026 | 1 | DINOv2 ViT-S/14 | 77.69 | 86.88 |  |  |  |  |  |  |
| SubspaceAD + official aug x7, VisA (ours-repro) | ours-repro 2026 | 1 | DINOv2 ViT-S/14 @448, layers -2..-8 |  |  | 86.16 | 97.17 |  |  |  |  |

## 零样本 zero-shot

| method | venue | shot | backbone | MVTec-AD I-AUROC | MVTec-AD P-AUROC | VisA I-AUROC | VisA P-AUROC | BTAD I-AUROC | BTAD P-AUROC | MPDD I-AUROC | MPDD P-AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|
| AnomalyVFM | CVPR 2026 | 0 | RADIO | 94.9 | 92.7 | 93.6 | 96.2 | 96.0 | 92.3 | 85.5 | 97.0 |
| DualAnchors | CVPR Findings 2026 | 0 | DINOv3 ViT-L/16 | 92.7 | 92.4 | 88.3 | 96.6 | 95.9 | 97.5 | 78.5 | 95.9 |
| CEAR | arXiv 2026 | 0 | MoonViT-SO-400M | 92.4 | 91.2 | 84.8 | 95.9 | 94.9 | 96.7 | 78.2 | 97.4 |
| Bayes-PFL | CVPR 2025 | 0 | CLIP ViT-L/14 | 92.3 |  | 87.0 |  | 93.2 | 93.9 | 81.2 | 97.8 |
| WinCLIP | CVPR 2023 | 0 | ViT-L/14 CLIP | 91.8 | 85.1 | 78.1 | 79.6 | 68.2 | 92.1 | 61.4 | 96.1 |
| FAPrompt | ICCV 2025 | 0 | CLIP ViT-L/14 | 91.1 |  | 82.8 |  | 90.7 | 95.8 | 76.6 | 95.5 |
| AACLIP | CVPR 2025 | 0 | CLIP ViT-L/14 | 90.5 |  | 84.6 |  | 94.8 | 97.3 | 75.1 | 96.7 |
| VisualAD | CVPR 2026 | 0 | DINOv2 ViT-L/14 | 90.1 |  |  |  |  | 88.2 |  |  |
| AdaCLIP | ECCV 2024 | 0 | CLIP ViT-L/14@336 | 89.2 | 88.7 | 85.8 | 95.5 | 88.6 | 92.1 | 76.0 | 96.1 |
| AnomalyCLIP | ICLR 2024 | 0 | CLIP ViT-L/14@336 |  |  |  |  | 88.2 | 94.2 | 77.5 | 96.5 |

## 覆盖度（有多少行真的报告了这个指标）

| dataset | metric | 报告行数 | 占比 |
|---|---|---|---|
| MVTec-AD | I-AUROC | 30 | 79% |
| MVTec-AD | P-AUROC | 24 | 63% |
| MVTec-AD | AUPRO | 18 | 47% |
| VisA | I-AUROC | 22 | 58% |
| VisA | P-AUROC | 18 | 47% |
| VisA | AUPRO | 14 | 37% |
| BTAD | I-AUROC | 16 | 42% |
| BTAD | P-AUROC | 17 | 45% |
| MPDD | I-AUROC | 13 | 34% |
| MPDD | P-AUROC | 13 | 34% |

## 与靶子的差距

| dataset | metric | ours | 表中报告该指标的 n | 被我们超过 | 占比 |
|---|---|---|---|---|---|
| MVTec-AD | I-AUROC | 94.8 | 29 | 16 | 55% |
| MVTec-AD | P-AUROC | 96.7 | 23 | 12 | 52% |
| MVTec-AD | AUPRO | 92.7 | 17 | 9 | 53% |
