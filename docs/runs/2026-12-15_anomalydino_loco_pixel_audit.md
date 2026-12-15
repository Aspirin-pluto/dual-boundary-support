# 2026-12-15 AnomalyDINO MVTec LOCO pixel cells: HOLD closure

## Issue

The T1 table displayed AnomalyDINO MVTec LOCO Pixel AUROC / AU-PRO as
**91.1 / 88.3**. An independent recomputation (2026-12-15) found that these
values equal the first class `breakfast_box` (`0.9111771390451004` /
`0.883246473869966`), not a five-class macro. The error originated from the
early one-off script `scripts/tmp_fill_ad_loco_pix.py` (removed in the
HOLD-closure commit), which wrote only the first class into the table.

## Evidence

Source directory:
`third_party/AnomalyDINO/results_LOCO/dinov2_vits14_672/1-shot_preprocess=agnostic/`

- `metrics_seed=0.json` (SHA-256
  `1AE25B380036F60167B7234004EFF8D24ED05B1A396ACC8CB444BF85FFD4AC75`):
  five-class means `mean_segmentation_au_roc = 0.9060750478312667` and
  `mean_au_pro = 0.7920673588075247`; `mean_classification_au_roc = 0.6338`,
  `mean_classification_ap = 0.7580` (full-test image metrics).
  Per-class seg AUROC / AU-PRO:
  - `breakfast_box`: 0.9111771390451004 / 0.883246473869966
  - `juice_bottle`: 0.8341207890877523 / 0.7672242726592187
  - `pushpins`: 0.8886138642688949 / 0.6947093189204542
  - `screw_bag`: 0.9352668199944317 / 0.8073221333159131
  - `splicing_connectors`: 0.9611966267601542 / 0.8078345952720719
- `args.yaml` / `preprocess.yaml`: DINOv2 ViT-S/14, resolution 672, 1-shot,
  faiss on CPU; rotation augmentation for LOCO.
- `measurements_seed=0.csv`: 1,568 image rows across five classes
  (breakfast_box 275, juice_bottle 330, pushpins 310, screw_bag 341,
  splicing_connectors 312).
- `runs/anomalydino_loco_seg2.log`: per-class skip messages and the same
  AUROC / AU-PRO values as the JSON.

## Mask denominator (why 1,013 images are evaluated)

`data/loco_mvtec` has 575 good images, 432 structural-anomaly images (all with
masks), and 555 logical-anomaly images, of which only 6 have masks. The local
copy of `third_party/AnomalyDINO/src/post_eval.py` skips anomalous test images
without ground-truth masks (the upstream evaluator would raise an error).
Skipped logical-anomaly images by class: 82, 140, 90, 136, 107 = 555.
Evaluated: 575 good + 432 structural + 6 logical = **1,013** images.

## Resolution

- Replace T1 AnomalyDINO LOCO Pixel AUROC: 91.1 -> **90.6†**
- Replace T1 AnomalyDINO LOCO AU-PRO: 88.3 -> **79.2†**
- HOLD is closed (remaining HOLD = 0).
- Both MVTec LOCO pixel rows stay without bold/underline and are not ranked,
  because methods differ in their normal/structural/logical subsets and mask
  handling. The MVTec/VisA four-metric average is unchanged.

## Reproduction command (requires local third_party datasource)

The archived metrics can be re-read with:
`python -c "import json; d=json.load(open(r'third_party/AnomalyDINO/results_LOCO/dinov2_vits14_672/1-shot_preprocess=agnostic/metrics_seed=0.json')); print(d)"`
The original fill script is removed; `scripts/make_table_docx.py` and
`docs/tables/T1_big_table.md` carry the corrected values.
