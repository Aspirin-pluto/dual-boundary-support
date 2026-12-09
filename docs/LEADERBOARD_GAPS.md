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
