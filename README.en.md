# One-shot industrial anomaly detection

[![Research checks](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml) · [中文](README.md) · [Benchmark table](docs/tables/T1_big_table.md) · [Experiment index](research/README.md) · [All comparisons](research/results/summary.csv) · [Code map](experiments/README.md)

A single normal image rarely spans all normal appearances. Repeated structures in a query can help explain that variation. They can also let adjacent pieces of a scratch explain one another. We study when a detector should accept support from the query itself.

## What changed?

- [Boundary support](docs/boundary-study.md). With a matched support budget, synthesized points underperformed raw anchors in the initial study. The repository retains its original name and the [frozen evidence](docs/runs/).
- [Global and local subspaces](research/results/glsf/). Across two datasets and three seeds, most of the gain over a global model was also captured by the local model alone.
- [SmallBoth](experiments/single_reference/R11/smallboth.py). A two-depth readout improved image ranking while retaining the Free heatmap.
- [Dedup](experiments/single_reference/R17/policy.py). We suppress repeated local donors in a small model, then restore a bounded fraction of the score removed by borrowing in the full detector. A matched control restores the same total score per image.

| R17 cohort | SmallBoth image AUROC | Dedup image AUROC | SmallBoth AUPRO | Dedup AUPRO | Dedup vs matched recovery, AUPRO gain |
|---|---:|---:|---:|---:|---:|
| Development, 10 classes | 88.32 | 88.09 | 37.72 | 38.35 | +0.27 |
| Historical, 3 classes | 96.31 | 96.33 | 64.82 | 65.04 | +0.13 |
| Transfer, 4 classes | 91.96 | 92.93 | 51.63 | 53.96 | +0.20 |

The localization metric integrates up to 1% background FPR. Each class has 64 queries evaluated against five normal references, one reference per run. The four transfer classes were first examined in R14 and reused. Of the 17 observed classes, 13 improved in localization and seven improved in both image AUROC and localization. Guard still reached 93.81 and 56.31 on the four transfer classes. [R18](research/rounds/R18.md) found that product-level intervals for the spatial effect crossed zero after matching donor counts. These experiments do not establish consistent superiority on unseen products.

The [T1 table](docs/tables/T1_big_table.md) is a separate historical comparison. Its final column is a PCA baseline. The [source ledger](research/results/T1/cells.csv) identifies 42 quoted entries, 16 official-code rerun entries, 16 local PCA entries and 22 missing values. The [review study](research/REVIEW.md) counted 325 label queries versus 474 across 26 new lots with one approval. That saving measures review effort, independently of detector quality.

## Verify locally

Run from the repository root with Python 3.11 or later. The first two commands use the standard library. The demo and tests require NumPy.

```bash
python scripts/repro/verify_research.py
python scripts/repro/make_tables.py --check
python -m pip install numpy
python -m src.single_reference
python -m unittest discover -s tests -p "test_research*.py"
```

The verifier recomputes image AUROC, AP and FPR at 90% recall for 6,255 groups from 400,320 method scores. Pixel metrics are aggregated from stored measurements. Raw images, complete masks, pretrained weights and feature caches are excluded. See the [cohort manifest](research/results/cohorts.csv), [evaluation protocol](research/PROTOCOL.md), [citation](CITATION.cff) and [license](LICENSE).
