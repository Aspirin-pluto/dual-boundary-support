# C1 across seeds (8 classes x 3 seeds, metric = pixel_auroc)

| class | v7 (direct anchors) | v5line (line) | v5shuffle (shuffle) | v5 (paired) |
|---|---|---|---|---|
| candle | 0.9112 ± 0.0304 | 0.9011 ± 0.0221 | 0.8605 ± 0.0189 | 0.7870 ± 0.0466 |
| capsules | 0.6859 ± 0.0955 | 0.7291 ± 0.0273 | 0.6407 ± 0.0449 | 0.5677 ± 0.0608 |
| cashew | 0.7352 ± 0.1447 | 0.8337 ± 0.0709 | 0.7422 ± 0.1351 | 0.5800 ± 0.1870 |
| chewinggum | 0.9543 ± 0.0213 | 0.9622 ± 0.0160 | 0.9490 ± 0.0241 | 0.9046 ± 0.0509 |
| fryum | 0.3911 ± 0.1560 | 0.6368 ± 0.1395 | 0.4694 ± 0.1791 | 0.3104 ± 0.1124 |
| macaroni1 | 0.5449 ± 0.1171 | 0.7150 ± 0.1023 | 0.5254 ± 0.1209 | 0.3999 ± 0.1293 |
| macaroni2 | 0.4870 ± 0.2117 | 0.6196 ± 0.1933 | 0.4317 ± 0.2048 | 0.3157 ± 0.1611 |
| pipe_fryum | 0.4863 ± 0.2779 | 0.7175 ± 0.1005 | 0.5331 ± 0.1769 | 0.3067 ± 0.1604 |

## Mean over classes

| arm | mean | sd over classes | n |
|---|---|---|---|
| v7 (direct anchors) | 0.6495 | 0.2481 | 24 |
| v5line (line) | 0.7644 | 0.1540 | 24 |
| v5shuffle (shuffle) | 0.6440 | 0.2215 | 24 |
| v5 (paired) | 0.5215 | 0.2488 | 24 |

## Paired comparison vs v7 (direct anchors)

| arm | mean diff | sd of diff | t | p (normal approx.) | n pairs |
|---|---|---|---|---|---|
| v5line (line) | -0.1149 | 0.1495 | -3.76 | 0.000167 | 24 |
| v5shuffle (shuffle) | +0.0055 | 0.1112 | 0.24 | 0.81 | 24 |
| v5 (paired) | +0.1280 | 0.0889 | 7.06 | 1.72e-12 | 24 |
