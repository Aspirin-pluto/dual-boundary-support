# C1 across seeds (8 classes x 3 seeds, metric = image_auroc)

| class | v7 (direct anchors) | v5line (line) | v5shuffle (shuffle) | v5 (paired) |
|---|---|---|---|---|
| candle | 0.7236 ± 0.0123 | 0.6996 ± 0.0418 | 0.6646 ± 0.0339 | 0.6407 ± 0.0543 |
| capsules | 0.6516 ± 0.0428 | 0.6248 ± 0.0570 | 0.5765 ± 0.0749 | 0.6020 ± 0.0474 |
| cashew | 0.7193 ± 0.0188 | 0.6982 ± 0.0162 | 0.7012 ± 0.0659 | 0.6877 ± 0.0448 |
| chewinggum | 0.8925 ± 0.0373 | 0.9049 ± 0.0361 | 0.8930 ± 0.0407 | 0.8679 ± 0.0562 |
| fryum | 0.5467 ± 0.0367 | 0.5615 ± 0.0687 | 0.5349 ± 0.0737 | 0.5492 ± 0.0549 |
| macaroni1 | 0.6364 ± 0.0250 | 0.5958 ± 0.0524 | 0.5804 ± 0.0479 | 0.5701 ± 0.0367 |
| macaroni2 | 0.5606 ± 0.0163 | 0.5546 ± 0.0252 | 0.5481 ± 0.0356 | 0.5622 ± 0.0141 |
| pipe_fryum | 0.6332 ± 0.0688 | 0.6104 ± 0.0797 | 0.6137 ± 0.0746 | 0.5731 ± 0.0404 |

## Mean over classes

| arm | mean | sd over classes | n |
|---|---|---|---|
| v7 (direct anchors) | 0.6705 | 0.1093 | 24 |
| v5line (line) | 0.6562 | 0.1186 | 24 |
| v5shuffle (shuffle) | 0.6390 | 0.1242 | 24 |
| v5 (paired) | 0.6316 | 0.1092 | 24 |

## Paired comparison vs v7 (direct anchors)

| arm | mean diff | sd of diff | t | p (normal approx.) | n pairs |
|---|---|---|---|---|---|
| v5line (line) | +0.0143 | 0.0351 | 1.99 | 0.0464 | 24 |
| v5shuffle (shuffle) | +0.0314 | 0.0431 | 3.57 | 0.000354 | 24 |
| v5 (paired) | +0.0389 | 0.0400 | 4.76 | 1.98e-06 | 24 |
