# One-shot track: where we stand (2026-12-09)

All numbers below are DINOv2 ViT-S/14 at 448 px, 1 normal reference image per class, the
15 MVTec AD classes, no anomalous image used for fitting.

## 1. Our rows

| row | image AUROC | pixel AUROC | source | status |
|---|---|---|---|---|
| ours: nearest-patch memory readout | **0.7769** | **0.8688** | `runs/one_shot/memory_vits448.json` | own run, no training |
| same-backbone reference: SubspaceAD (official code, our repro) | 0.9451 | 0.9684 | `runs/baselines/subspacead_1shot_res448_vits448_*.csv` | official implementation, ViT-S@448 |
| 70th-percentile target on the table | 0.966 | — | `docs/LEADERBOARD.md` | derived, n=7 one-shot rows |

Gap to the same-backbone reference: **16.8 points of image AUROC**. The supports never enter
that gap — the scorer underneath is far too weak.

## 2. Per-class failure pattern of the memory readout

| class | image AUROC | pixel AUROC |
|---|---|---|
| screw | 0.431 | 0.664 |
| capsule | 0.546 | 0.828 |
| hazelnut | 0.565 | 0.940 |
| transistor | 0.570 | 0.760 |
| toothbrush | 0.600 | 0.917 |
| pill | 0.681 | 0.854 |
| zipper | 0.755 | 0.694 |

Four classes sit at or below chance on the image level while their pixel AUROC is 0.76–0.94:
the map localises the defect but the image-level maximum is dominated by background patches.
A coreset of 10 patches cannot cover the normal appearance of a textured or multi-pose class.

## 3. Supports added to the official scorer (the decisive test)

The official SubspaceAD code is patched locally (`third_party/SubspaceAD/main.py`,
`_dbs_augment`, driven by `DBS_SUPPORTS` / `DBS_SUPPORT_RATIO` / `DBS_SUPPORT_ALPHA`) so the
PCA fitting cloud receives 50 % extra synthesised tokens. Same backbone, same reference image,
same scoring; only the fitting cloud changes.

| arm | image AUROC | pixel AUROC | AUPRO | vs official |
|---|---|---|---|---|
| official (no supports) | 0.9451 | 0.9684 | 0.9265 | — |
| **ours: shrink supports (alpha 0.45)** | 0.9440 | 0.9682 | 0.9261 | **-0.0012** (2/15 classes up) |
| control: gaussian-noise supports | 0.9303 | 0.9637 | 0.9178 | -0.0148 (2/15 classes up) |

15 classes, one reference image, fixed seed. Raw CSVs `runs/baselines/*full_{none,shrink,jitter}_*.csv`,
chain log `runs/supports_on_official/chain.log`.

Reading: on a strong one-class scorer the supports move nothing (-0.1 point, inside the
class-to-class spread), while equal-budget noise supports hurt by 1.5 points. Same ordering as
C1 (v5line vs v5shuffle), now on an official SOTA base, so it cannot be blamed on a weak
re-implementation.

## 4. What this rules out

- Any "support synthesis" claim evaluated on top of the weak memory row: the base is so low
  that a 1–2 point movement is noise (see `docs/ABLATION.md`).
- Comparing our row with ViT-L@672 papers: 8 GB of VRAM cannot hold that backbone, so the table
  must carry a `backbone` column (it does).

## 5. Backbone swap does not rescue the row

DINOv2 ViT-B/14 at 448 px (weights fetched with `scripts/repro/fetch_dinov2.py`, official code
unchanged, same 1-shot protocol) on the three hardest classes:

| class | ViT-S/448 | ViT-B/448 |
|---|---|---|
| bottle | 0.9937 | 1.0000 |
| screw | 0.5048 | 0.5108 |
| capsule | 0.9805 | 0.6598 |
| mean (3 classes) | 0.826 | 0.7235 |

The larger backbone is *worse* on capsule, so "the papers above 96 only use ViT-L" is not the
whole explanation: at this protocol the bottleneck is how one reference image is turned into a
normal model, not the width of the encoder. ViT-L @672 stays untested (needs >8 GB).

## 6. Next step

1. Supports on the official base: done, no gain (section 3).
2. Therefore the 1-shot row stays as the reproduction of an official baseline, and the paper
   reports the negative result plus the "support hardness" mechanism.
3. Remaining leaderboard gap: BTAD rows (23 % coverage). Top-venue papers rarely report BTAD, so
   rows are added only from primary papers, never from blogs or lower-tier venues.
