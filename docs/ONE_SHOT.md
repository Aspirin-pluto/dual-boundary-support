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

## 6. Cheap lever that does work: augment the single reference image

Everything above says "one image is not enough to fit a normal model". The cheapest way to test
that is to give the memory more views of the *same* image (flip, 90/180 rotation, brightness
±25 %, central 84 % crop), i.e. test-time augmentation of the reference. No training, no extra
labels, no extra capture:

| memory | image AUROC | pixel AUROC |
|---|---|---|
| 1 image, coreset 1 % (55 patches) | 0.7769 | 0.8688 |
| 8 views (1 + 7 aug), coreset 5 % (409 patches) | **0.9272** | **0.9512** |

Gains are class-dependent: capsule 0.546 → 0.907, bottle 0.916 → 1.000, screw only 0.431 → 0.581.
Screw stays the floor of this dataset. Against the 1-shot target line (94.6 image) this is −1.9,
against the official SubspaceAD reproduction (94.5/96.8) it is −1.8 image / −1.7 pixel.

This is a *baseline correction*, not a contribution: UniVAD v2 and SubspaceAD both enlarge the
reference set one way or another, so our earlier 77.7 row was an unfair comparison. The row must
be reported with augmentation and labelled as such.

## 7. Augmentation is the lever, and it also lifts the official base

Same 15 classes, same encoder, same reference image; only the reference set changes:

| setup | image AUROC | pixel AUROC | AUPRO | beats external few/zero rows |
|---|---|---|---|---|
| SubspaceAD k=1, no augmentation | 94.51 | 96.84 | 92.65 | 65 % (11/17) |
| SubspaceAD k=1 + official aug x7 | **96.06** | 97.03 | 93.30 | **76 % (13/17)** |
| SubspaceAD, 8 fixed views, k=8 | 94.77 | 96.72 | 92.74 | 65 % |
| ours: memory kNN + 16 views, zero training | 93.82 | 95.31 | - | 59 % (10/17) |

Three readings, in order of importance:

1. **The numeric bar (beat 70 % of the table) is reached at 96.06** — but by the official method
   with its own augmentation code, not by anything we invented. Section 3 already measured our
   support points on this base at 0.00, so the honest attribution is "reproduction + official
   augmentation", and the row is labelled `ours-repro` in the CSV.
2. **Random diverse views beat hand-picked views** (96.06 vs 94.77 at the same 8-image budget):
   the gain comes from covering appearance variation, not from a clever selection rule. This kills
   the "we choose better views" contribution before it is proposed.
3. Our own memory floor moves 77.69 → 93.82 with augmentation alone, i.e. most of the "1-shot is
   hard" gap was an under-specified reference set, not missing method.

## 8. Next step

1. Supports on the official base: done, no gain (section 3); with augmentation the base is at the
   70th percentile, so there is nothing left for the support mechanism to add on MVTec.
2. The paper's 1-shot row must therefore be the reproduction with augmentation, and the negative
   result stands as the mechanism finding.
3. Remaining leaderboard gap: BTAD rows (23 % coverage). Top-venue papers rarely report BTAD, so
   rows are added only from primary papers, never from blogs or lower-tier venues.

## 9. VisA: the same recipe is 7 points short at image level

12 classes, ViT-S/14 @448, official augmentation x7, 1-shot:

| metric | ours-repro | published SubspaceAD (ViT-L @672, 1-shot) | published 4-shot |
|---|---|---|---|
| image AUROC | 86.16 | 93.2 | 94.7 |
| pixel AUROC | 97.17 | 98.2 | 98.4 |
| AUPRO | 90.30 | 88.5 | 91.6 |

Pixel-level is within 1.0 of the published number; **image-level is 7 points behind**, which is the
opposite pattern to MVTec (where we were 1 point behind). The damage is concentrated in the PCB
classes and macaroni2: pcb3 0.708, pcb2 0.768, macaroni2 0.649, pcb1 0.818.

Resolution probe on exactly those four classes: 448 → 672 moves pcb1 0.818→0.892, pcb2 0.768→0.806,
macaroni2 0.649→0.663, pcb3 0.708→0.691 (mean 0.736→0.763). So resolution helps a little but does
not close 7 points; the rest is likely the ViT-L vs ViT-S gap that MVTec does not expose.

Consequence for the target sheet: on VisA the reproduction sits at the 50th percentile (8/16
few/zero rows), and reaching the 70th percentile there needs either a bigger encoder or a
VisA-specific fix. It is not reachable by tuning the augmentation budget alone.
