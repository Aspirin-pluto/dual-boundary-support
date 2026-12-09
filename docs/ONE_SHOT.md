# One-shot track: where we stand (2026-12-09)

All numbers below are DINOv2 ViT-S/14 at 448 px, 1 normal reference image per class, the
15 MVTec AD classes, no anomalous image used for fitting. Raw JSON: `runs/one_shot/`.

## 1. What we have

| row | image AUROC | pixel AUROC | source | status |
|---|---|---|---|---|
| ours: nearest-patch memory readout | **0.7769** | **0.8688** | `runs/one_shot/memory_vits448.json` | own run, no training |
| same-backbone reference: SubspaceAD (official code, our repro) | 0.9451 | 0.9684 | `runs/baselines/subspacead_1shot_res448_vits448_*.csv` | official implementation, ViT-S@448 |
| 70th-percentile target on the table | 0.966 | — | `docs/LEADERBOARD.md` | derived, n=7 one-shot rows |

Gap to the same-backbone reference: **16.8 points of image AUROC**; gap to the target line:
18.9 points. The supports never enter this gap yet — the scorer underneath is far too weak.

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

## 3. What this rules out

- Any "support synthesis" claim that is evaluated on top of this memory: the base row is so
  low that a 1–2 point movement is noise (see the C1 ablation, `docs/ABLATION.md`).
- Comparing our row with ViT-L@672 papers: 8 GB of VRAM cannot hold that backbone, and the
  table must therefore carry a `backbone` column (it does).

## 4. Next step (ordered)

1. Replace the memory readout by the official SubspaceAD scorer and re-fit it *with* our
   synthesised supports added to the fitting cloud — same code, same protocol, one variable.
2. Only if that moves image AUROC by >= 0.5 point, run the 4-dataset matrix.
3. Otherwise the paper reports the negative result plus the "support hardness" mechanism, and
   the 1-shot row stays as the reproduction of an official baseline.
