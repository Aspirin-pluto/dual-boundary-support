# 1-shot / zero-shot target sheet

Slice of `docs/leaderboard.csv` restricted to few-shot and zero-shot tracks; full-shot
rows are excluded because they train on the whole normal set and are not a fair target.

| method | venue | year | track | backbone | shot | MVTec I | MVTec P | VisA I | VisA P | verified |
|---|---|---|---|---|---|---|---|---|---|---|
| UniVAD v2 | arXiv | 2026 | few | frozen encoders | 1 | 98.1 | 96.4 | 93.8 | 98.2 | partial |
| SubspaceAD | CVPR | 2026 | few | DINOv2 ViT-L/14 @672 | 4 | 98.0 | 97.9 | 94.7 | 98.4 | true |
| SubspaceAD | CVPR | 2026 | few | DINOv2 ViT-L/14 @672 | 1 | 97.1 | 97.5 | 93.2 | 98.2 | true |
| AnomalyDINO | WACV | 2025 | few | DINOv2 ViT-S/14 | 1 | 96.6 | 96.8 | 87.4 | 97.8 | true |
| AnomalyVFM | CVPR | 2026 | zero | RADIO | 0 | 94.9 | 92.7 | 93.6 | 96.2 | true |
| PromptAD | CVPR | 2024 | few | ViT-L/14 CLIP | 1 | 94.6 | 95.9 | 86.9 | 96.7 | true |
| SubspaceAD (our repro, ViT-S/448) | ours | 2026 | 1shot | DINOv2 ViT-S/14 | 1 | 94.5 | 96.8 | — | — | true |
| ours (supports on official base) | ours | 2026 | 1shot | DINOv2 ViT-S/14 | 1 | 94.40 | 96.82 | — | — | true |
| IIPAD | arXiv | 2024 | few | ViT-L/14 CLIP | 1 | 94.2 | 96.4 | 85.4 | 96.9 | true |
| WinCLIP | CVPR | 2023 | few | ViT-L/14 CLIP | 1 | 93.1 | 95.2 | 83.8 | 96.4 | true |
| DualAnchors | CVPR Findings | 2026 | zero | DINOv3 ViT-L/16 | 0 | 92.7 | 92.4 | 88.3 | 96.6 | true |
| CEAR | arXiv | 2026 | zero | MoonViT-SO-400M | 0 | 92.4 | 91.2 | 84.8 | 95.9 | true |
| Bayes-PFL | CVPR | 2025 | zero | CLIP ViT-L/14 | 0 | 92.3 | — | 87.0 | — | true |
| WinCLIP | CVPR | 2023 | zero | ViT-L/14 CLIP | 0 | 91.8 | 85.1 | 78.1 | 79.6 | true |
| FAPrompt | ICCV | 2025 | zero | CLIP ViT-L/14 | 0 | 91.1 | — | 82.8 | — | true |
| AACLIP | CVPR | 2025 | zero | CLIP ViT-L/14 | 0 | 90.5 | — | 84.6 | — | true |
| VisualAD | CVPR | 2026 | zero | DINOv2 ViT-L/14 | 0 | 90.1 | — | — | — | partial |
| AdaCLIP | ECCV | 2024 | zero | CLIP ViT-L/14@336 | 0 | 89.2 | 88.7 | 85.8 | 95.5 | partial |
| PatchCore | CVPR | 2022 | few | WideResNet-50 | 1 | 83.4 | 92.0 | 79.9 | 95.4 | true |
| ours (memory readout) | ours | 2026 | 1shot | DINOv2 ViT-S/14 | 1 | 77.69 | 86.88 | — | — | true |
| AnomalyCLIP | ICLR | 2024 | zero | CLIP ViT-L/14@336 | 0 | — | — | — | — | https://github.com/zqhang/AnomalyCLIP |

## Target lines

- rows on the 1-shot / zero-shot track: **21**
- MVTec image AUROC: best 98.100, 70th percentile **94.500**, median 92.900
- VisA image AUROC: best 94.700, 70th percentile **87.400**, median 86.350

## Where our rows sit

| row | MVTec I | gap to 70th pct | source |
|---|---|---|---|
| SubspaceAD (our repro, ViT-S/448) | 94.5 | +0.000 | runs/baselines/subspacead_1shot_res448_vits448_20261209_143840.csv |
| ours (memory readout) | 77.69 | -16.810 | runs/one_shot/memory_vits448.json |
| ours (supports on official base) | 94.40 | -0.100 | runs/baselines/subspacead_1shot_res448full_shrink_20261209_151854.csv |

Our rows are 1-shot, 448 px, DINOv2 ViT-S/14; papers above 96 often use ViT-L @ 672 px,
which does not fit an 8 GB card. The gap is therefore reported together with the backbone.
