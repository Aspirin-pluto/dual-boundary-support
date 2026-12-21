# Tables (generated)

Generated from frozen evidence by `scripts/repro/make_tables.py`.
Do not edit by hand: re-run the script instead. Machine-readable copy: [`results.csv`](results.csv).

Source files (sha256 of every JSON the tables below are built from):

- `docs/runs/c1/c1_round1.json` · `b3748c20b955`
- `docs/runs/c1_vitb/c1_vitb.json` · `edc5890d6c23`
- `docs/runs/c1/c1b_round1.json` · `52b670368401`
- `docs/runs/p1/p1_round1.json` · `91992b6106f1`
- `docs/runs/p1/p1_dup_control.json` · `b689a2eb2113`
- `docs/runs/p2/p2_metric.json` · `55b68be20398`
- `docs/runs/c2/c2_contam.json` · `7446c895e500`
- `docs/runs/v6/v6.json` · `b31d830e6949`
- `docs/runs/base/fewshot_k1_shotonly.json` · `74027398f9ff`

### C1 · four ways to build supports, matched budget (DINOv2 ViT-S/14)

`runs/c1/c1_round1.json` · `configs/c1_vits.json` · 16 rows · arms: v7, v5, v5line, v5shuffle · targets: capsules, candle, cashew, macaroni1

| arm | target | supports | pixel_auroc | pixel_ap | image_auroc |
|---|---|---|---|---|---|
| v7 | capsules | 2316 | 0.7728 | 0.0181 | 0.6577 |
| v7 | candle | 2316 | 0.9106 | 0.0474 | 0.7298 |
| v7 | cashew | 2316 | 0.7958 | 0.0819 | 0.7594 |
| v7 | macaroni1 | 2316 | 0.8126 | 0.0010 | 0.6325 |
| **v7** | **mean(4)** | **2316.0000** | **0.8229** | **0.0371** | **0.6948** |
| v5 | capsules | 2316 | 0.7011 | 0.0075 | 0.5307 |
| v5 | candle | 2316 | 0.8271 | 0.0177 | 0.6744 |
| v5 | cashew | 2316 | 0.6540 | 0.0312 | 0.7330 |
| v5 | macaroni1 | 2316 | 0.8085 | 0.0011 | 0.5591 |
| **v5** | **mean(4)** | **2316.0000** | **0.7477** | **0.0144** | **0.6243** |
| v5line | capsules | 2316 | 0.6980 | 0.0057 | 0.5578 |
| v5line | candle | 2316 | 0.8711 | 0.0384 | 0.7125 |
| v5line | cashew | 2316 | 0.7885 | 0.0675 | 0.8006 |
| v5line | macaroni1 | 2316 | 0.8498 | 0.0017 | 0.6059 |
| **v5line** | **mean(4)** | **2316.0000** | **0.8018** | **0.0283** | **0.6692** |
| v5shuffle | capsules | 2316 | 0.6784 | 0.0057 | 0.5825 |
| v5shuffle | candle | 2316 | 0.8596 | 0.0340 | 0.6974 |
| v5shuffle | cashew | 2316 | 0.6492 | 0.0250 | 0.7762 |
| v5shuffle | macaroni1 | 2316 | 0.8088 | 0.0012 | 0.5978 |
| **v5shuffle** | **mean(4)** | **2316.0000** | **0.7490** | **0.0165** | **0.6635** |

**Contrast — v7 − v5 (paired synthesis)** (mean over 4 targets)

| metric | v7 | v5 | Δ (A−B) | per-class Δ |
|---|---|---|---|---|
| pixel_auroc | 0.8229 | 0.7477 | +0.0753 | capsules +0.0717, candle +0.0835, cashew +0.1418, macaroni1 +0.0041 |
| pixel_ap | 0.0371 | 0.0144 | +0.0227 | capsules +0.0106, candle +0.0297, cashew +0.0507, macaroni1 -0.0001 |
| image_auroc | 0.6948 | 0.6243 | +0.0706 | capsules +0.1270, candle +0.0554, cashew +0.0264, macaroni1 +0.0734 |

### C1 · same protocol on ViT-B/14 (capacity control)

`runs/c1_vitb/c1_vitb.json` · `configs/c1_vitb.json` · 16 rows · arms: v7, v5, v5line, v5shuffle · targets: capsules, candle, cashew, macaroni1

| arm | target | supports | pixel_auroc | pixel_ap | image_auroc |
|---|---|---|---|---|---|
| v7 | capsules | 2316 | 0.8399 | 0.0483 | 0.6870 |
| v7 | candle | 2316 | 0.9575 | 0.0997 | 0.7686 |
| v7 | cashew | 2316 | 0.9171 | 0.1123 | 0.6344 |
| v7 | macaroni1 | 2316 | 0.7711 | 0.0008 | 0.5626 |
| **v7** | **mean(4)** | **2316.0000** | **0.8714** | **0.0653** | **0.6632** |
| v5 | capsules | 2316 | 0.6353 | 0.0059 | 0.5703 |
| v5 | candle | 2316 | 0.8221 | 0.0189 | 0.7211 |
| v5 | cashew | 2316 | 0.7069 | 0.0464 | 0.6160 |
| v5 | macaroni1 | 2316 | 0.5247 | 0.0003 | 0.4438 |
| **v5** | **mean(4)** | **2316.0000** | **0.6723** | **0.0179** | **0.5878** |
| v5line | capsules | 2316 | 0.7892 | 0.0308 | 0.6588 |
| v5line | candle | 2316 | 0.8830 | 0.0546 | 0.7173 |
| v5line | cashew | 2316 | 0.7633 | 0.0577 | 0.7246 |
| v5line | macaroni1 | 2316 | 0.6601 | 0.0005 | 0.4803 |
| **v5line** | **mean(4)** | **2316.0000** | **0.7739** | **0.0359** | **0.6452** |
| v5shuffle | capsules | 2316 | 0.6570 | 0.0063 | 0.5992 |
| v5shuffle | candle | 2316 | 0.8343 | 0.0348 | 0.7361 |
| v5shuffle | cashew | 2316 | 0.5808 | 0.0277 | 0.6498 |
| v5shuffle | macaroni1 | 2316 | 0.4670 | 0.0003 | 0.4691 |
| **v5shuffle** | **mean(4)** | **2316.0000** | **0.6348** | **0.0173** | **0.6136** |

**Contrast — v7 − v5 (paired synthesis)** (mean over 4 targets)

| metric | v7 | v5 | Δ (A−B) | per-class Δ |
|---|---|---|---|---|
| pixel_auroc | 0.8714 | 0.6723 | +0.1991 | capsules +0.2046, candle +0.1354, cashew +0.2102, macaroni1 +0.2464 |
| pixel_ap | 0.0653 | 0.0179 | +0.0474 | capsules +0.0424, candle +0.0808, cashew +0.0659, macaroni1 +0.0005 |
| image_auroc | 0.6632 | 0.5878 | +0.0754 | capsules +0.1167, candle +0.0475, cashew +0.0184, macaroni1 +0.1188 |

### C1b · supports placed at the learned boundary f0 (1-shot)

`runs/c1/c1b_round1.json` · `configs/c1b.json` · 12 rows · arms: v7, v5star, v5starshuf · targets: capsules, candle, cashew, macaroni1

| arm | target | supports | pixel_auroc | pixel_ap | image_auroc |
|---|---|---|---|---|---|
| v7 | capsules | 2316 | 0.7396 | 0.0124 | 0.6158 |
| v7 | candle | 2316 | 0.9103 | 0.0384 | 0.6944 |
| v7 | cashew | 2316 | 0.7400 | 0.0389 | 0.6116 |
| v7 | macaroni1 | 2316 | 0.8014 | 0.0009 | 0.6437 |
| **v7** | **mean(4)** | **2316.0000** | **0.7978** | **0.0226** | **0.6414** |
| v5star | capsules | 1758 | 0.5040 | 0.0031 | 0.4138 |
| v5star | candle | 1758 | 0.5813 | 0.0015 | 0.5230 |
| v5star | cashew | 1758 | 0.1969 | 0.0065 | 0.7838 |
| v5star | macaroni1 | 1758 | 0.4730 | 0.0003 | 0.5205 |
| **v5star** | **mean(4)** | **1758.0000** | **0.4388** | **0.0029** | **0.5603** |
| v5starshuf | capsules | 2106 | 0.7088 | 0.0062 | 0.5090 |
| v5starshuf | candle | 2106 | 0.8390 | 0.0200 | 0.6121 |
| v5starshuf | cashew | 2106 | 0.6258 | 0.0140 | 0.7760 |
| v5starshuf | macaroni1 | 2106 | 0.8501 | 0.0018 | 0.4925 |
| **v5starshuf** | **mean(4)** | **2106.0000** | **0.7559** | **0.0105** | **0.5974** |

**Contrast — v7(f0) − v5star** (mean over 4 targets)

| metric | v7 | v5star | Δ (A−B) | per-class Δ |
|---|---|---|---|---|
| pixel_auroc | 0.7978 | 0.4388 | +0.3590 | capsules +0.2356, candle +0.3290, cashew +0.5431, macaroni1 +0.3284 |
| pixel_ap | 0.0226 | 0.0029 | +0.0198 | capsules +0.0093, candle +0.0369, cashew +0.0324, macaroni1 +0.0006 |
| image_auroc | 0.6414 | 0.5603 | +0.0811 | capsules +0.2020, candle +0.1714, cashew -0.1722, macaroni1 +0.1232 |

### P1 · does the abnormal side carry information the normal side does not?

`runs/p1/p1_round1.json` · `configs/p1.json` · 12 rows · arms: both, abn_heavy, norm_heavy · targets: capsules, candle, cashew, macaroni1

| arm | target | supports | pixel_auroc | pixel_ap | image_auroc |
|---|---|---|---|---|---|
| both | capsules | 2316 | 0.8395 | 0.0280 | 0.5965 |
| both | candle | 2316 | 0.9024 | 0.0359 | 0.7041 |
| both | cashew | 2316 | 0.8496 | 0.1230 | 0.7426 |
| both | macaroni1 | 2316 | 0.8359 | 0.0011 | 0.5799 |
| **both** | **mean(4)** | **2316.0000** | **0.8569** | **0.0470** | **0.6558** |
| abn_heavy | capsules | 2316 | 0.8711 | 0.0750 | 0.7715 |
| abn_heavy | candle | 2316 | 0.9185 | 0.0792 | 0.7526 |
| abn_heavy | cashew | 2316 | 0.9243 | 0.2987 | 0.7930 |
| abn_heavy | macaroni1 | 2316 | 0.8934 | 0.0027 | 0.5898 |
| **abn_heavy** | **mean(4)** | **2316.0000** | **0.9018** | **0.1139** | **0.7267** |
| norm_heavy | capsules | 2316 | 0.6482 | 0.0065 | 0.5327 |
| norm_heavy | candle | 2316 | 0.8677 | 0.0257 | 0.6911 |
| norm_heavy | cashew | 2316 | 0.5850 | 0.0191 | 0.6164 |
| norm_heavy | macaroni1 | 2316 | 0.6883 | 0.0005 | 0.5691 |
| **norm_heavy** | **mean(4)** | **2316.0000** | **0.6973** | **0.0129** | **0.6023** |

### P1b · unique-anchor control (is the abnormal-side gain just repetition?)

`runs/p1/p1_dup_control.json` · `configs/p1_dup.json` · 8 rows · arms: abn_heavy, abn_dup400 · targets: capsules, candle, cashew, macaroni1

| arm | target | supports | pixel_auroc | pixel_ap | image_auroc |
|---|---|---|---|---|---|
| abn_heavy | capsules | 2316 | 0.8711 | 0.0750 | 0.7715 |
| abn_heavy | candle | 2316 | 0.9185 | 0.0792 | 0.7526 |
| abn_heavy | cashew | 2316 | 0.9243 | 0.2987 | 0.7930 |
| abn_heavy | macaroni1 | 2316 | 0.8934 | 0.0027 | 0.5898 |
| **abn_heavy** | **mean(4)** | **2316.0000** | **0.9018** | **0.1139** | **0.7267** |
| abn_dup400 | capsules | 2316 | 0.8843 | 0.0772 | 0.7767 |
| abn_dup400 | candle | 2316 | 0.9287 | 0.0858 | 0.7592 |
| abn_dup400 | cashew | 2316 | 0.9475 | 0.3156 | 0.7916 |
| abn_dup400 | macaroni1 | 2316 | 0.9085 | 0.0030 | 0.5944 |
| **abn_dup400** | **mean(4)** | **2316.0000** | **0.9173** | **0.1204** | **0.7305** |

### P2 · boundary-band metrics and the fusion vs memory readout

`runs/p2/p2_metric.json` · `configs/p2.json` · 12 rows · arms: memory, f, fusion · targets: capsules, candle, cashew, macaroni1

| arm | target | pixel_auroc | band_auroc | band_ap | image_auroc |
|---|---|---|---|---|---|
| memory | capsules | 0.8376 | 0.5535 | 0.5913 | 0.5600 |
| memory | candle | 0.9048 | 0.5272 | 0.4670 | 0.6131 |
| memory | cashew | 0.9183 | 0.5785 | 0.6002 | 0.7430 |
| memory | macaroni1 | 0.5394 | 0.5395 | 0.3637 | 0.6123 |
| **memory** | **mean(4)** | **0.8000** | **0.5497** | **0.5056** | **0.6321** |
| f | capsules | 0.7396 | 0.5213 | 0.5607 | 0.6158 |
| f | candle | 0.9103 | 0.4751 | 0.4184 | 0.6944 |
| f | cashew | 0.7400 | 0.5268 | 0.5646 | 0.6116 |
| f | macaroni1 | 0.8014 | 0.5151 | 0.3477 | 0.6437 |
| **f** | **mean(4)** | **0.7978** | **0.5096** | **0.4728** | **0.6414** |
| fusion | capsules | 0.8486 | 0.5454 | 0.5772 | 0.6943 |
| fusion | candle | 0.9355 | 0.5054 | 0.4402 | 0.7563 |
| fusion | cashew | 0.8911 | 0.5477 | 0.5792 | 0.6246 |
| fusion | macaroni1 | 0.7244 | 0.5381 | 0.3614 | 0.6461 |
| **fusion** | **mean(4)** | **0.8499** | **0.5342** | **0.4895** | **0.6803** |

### C2 · false-alarm contamination dose-response

`runs/c2/c2_contam.json` · `configs/c2.json` · 28 rows · arms: c0, c10, c10filt, c25, c25filt, c50, c50filt · targets: capsules, candle, cashew, macaroni1

| arm | target | supports | pixel_auroc | pixel_ap | image_auroc |
|---|---|---|---|---|---|
| c0 | capsules | 2316 | 0.7973 | 0.0386 | 0.6152 |
| c0 | candle | 2316 | 0.9156 | 0.0583 | 0.6392 |
| c0 | cashew | 2316 | 0.7948 | 0.0457 | 0.4112 |
| c0 | macaroni1 | 2316 | 0.8446 | 0.0012 | 0.5433 |
| **c0** | **mean(4)** | **2316.0000** | **0.8381** | **0.0360** | **0.5522** |
| c10 | capsules | 2316 | 0.8102 | 0.0224 | 0.6285 |
| c10 | candle | 2316 | 0.9395 | 0.0665 | 0.6923 |
| c10 | cashew | 2316 | 0.8075 | 0.0643 | 0.5022 |
| c10 | macaroni1 | 2316 | 0.7696 | 0.0008 | 0.5574 |
| **c10** | **mean(4)** | **2316.0000** | **0.8317** | **0.0385** | **0.5951** |
| c10filt | capsules | 2216 | 0.8161 | 0.0346 | 0.6145 |
| c10filt | candle | 2216 | 0.9216 | 0.0614 | 0.6663 |
| c10filt | cashew | 2216 | 0.7610 | 0.0504 | 0.5006 |
| c10filt | macaroni1 | 2216 | 0.8200 | 0.0010 | 0.5456 |
| **c10filt** | **mean(4)** | **2216.0000** | **0.8297** | **0.0369** | **0.5817** |
| c25 | capsules | 2316 | 0.7621 | 0.0125 | 0.6115 |
| c25 | candle | 2316 | 0.9265 | 0.0567 | 0.6853 |
| c25 | cashew | 2316 | 0.6885 | 0.0352 | 0.5890 |
| c25 | macaroni1 | 2316 | 0.7081 | 0.0006 | 0.5318 |
| **c25** | **mean(4)** | **2316.0000** | **0.7713** | **0.0263** | **0.6044** |
| c25filt | capsules | 2216 | 0.7717 | 0.0159 | 0.6078 |
| c25filt | candle | 2216 | 0.9017 | 0.0487 | 0.6682 |
| c25filt | cashew | 2216 | 0.6489 | 0.0313 | 0.6214 |
| c25filt | macaroni1 | 2216 | 0.7248 | 0.0006 | 0.5433 |
| **c25filt** | **mean(4)** | **2216.0000** | **0.7618** | **0.0241** | **0.6102** |
| c50 | capsules | 2316 | 0.7684 | 0.0114 | 0.6182 |
| c50 | candle | 2316 | 0.9095 | 0.0482 | 0.6524 |
| c50 | cashew | 2316 | 0.7039 | 0.0364 | 0.6556 |
| c50 | macaroni1 | 2316 | 0.7459 | 0.0007 | 0.5213 |
| **c50** | **mean(4)** | **2316.0000** | **0.7819** | **0.0242** | **0.6119** |
| c50filt | capsules | 2216 | 0.7669 | 0.0120 | 0.6048 |
| c50filt | candle | 2216 | 0.8899 | 0.0457 | 0.6445 |
| c50filt | cashew | 2216 | 0.6741 | 0.0356 | 0.6774 |
| c50filt | macaroni1 | 2216 | 0.7375 | 0.0007 | 0.5404 |
| **c50filt** | **mean(4)** | **2216.0000** | **0.7671** | **0.0235** | **0.6168** |

### v6 · frozen inference-time support conditioning

`runs/v6/v6.json` · `configs/v6.json` · 12 rows · arms: memory, v6, v6mem · targets: capsules, candle, cashew, macaroni1

| arm | target | pixel_auroc | band_auroc | image_auroc |
|---|---|---|---|---|
| memory | capsules | 0.8376 | 0.6783 | 0.5600 |
| memory | candle | 0.9048 | 0.7390 | 0.6131 |
| memory | cashew | 0.9183 | 0.7409 | 0.7430 |
| memory | macaroni1 | 0.5394 | 0.5338 | 0.6123 |
| **memory** | **mean(4)** | **0.8000** | **0.6730** | **0.6321** |
| v6 | capsules | 0.4655 | 0.4935 | 0.4893 |
| v6 | candle | 0.8527 | 0.6571 | 0.6710 |
| v6 | cashew | 0.6297 | 0.5912 | 0.7378 |
| v6 | macaroni1 | 0.5070 | 0.4976 | 0.5123 |
| **v6** | **mean(4)** | **0.6138** | **0.5599** | **0.6026** |
| v6mem | capsules | 0.6844 | 0.5813 | 0.5373 |
| v6mem | candle | 0.9021 | 0.7064 | 0.6378 |
| v6mem | cashew | 0.7805 | 0.6271 | 0.7392 |
| v6mem | macaroni1 | 0.5278 | 0.5093 | 0.5078 |
| **v6mem** | **mean(4)** | **0.7237** | **0.6060** | **0.6055** |

### Baseline · 1-shot memory readout (K=1 normal image per class)

`runs/base/fewshot_k1_shotonly.json` · `configs/baseline_1shot.json` · 4 rows · arms: v0_fewshot_base · targets: capsules, candle, cashew, macaroni1

| variant | target | memory_patches | pixel_auroc | pixel_ap | image_auroc |
|---|---|---|---|---|---|
| v0_fewshot_base | capsules | 1024 | 0.9339 | 0.1379 | 0.8237 |
| v0_fewshot_base | candle | 1024 | 0.9857 | 0.2712 | 0.8216 |
| v0_fewshot_base | cashew | 1024 | 0.9955 | 0.7458 | 0.8894 |
| v0_fewshot_base | macaroni1 | 1024 | 0.8040 | 0.0017 | 0.6713 |
| **v0_fewshot_base** | **mean(4)** | **1024.0000** | **0.9298** | **0.2892** | **0.8015** |
