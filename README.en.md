# One-shot industrial anomaly detection

[![Research checks](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Aspirin-pluto/dual-boundary-support/actions/workflows/ci.yml) · [中文](README.md) · [BB benchmark](docs/tables/Table_1_BB.md) · [Experiment index](research/README.md) · [Earlier results](research/results/summary.csv) · [Code map](experiments/README.md)

A single normal image rarely spans all normal appearances. Repeated structures in a query can help explain that variation. They can also let adjacent pieces of a scratch explain one another. We study when a detector should accept support from the query itself.

## Current evidence through R195

| Study | What the data support | Resources |
|---|---|---|
| [R195 · Frozen BB](research/R195.md) | The four public datasets cover 38 categories and 5,913 test images. Each run uses one reference. Scores are pending until all five runs per category are complete for a dataset. Only MVTec AD and VisA enter the average. | [Table](docs/tables/Table_1_BB.md) · [PDF](docs/tables/Table_1_BB.pdf) · [Excel](docs/tables/Table_1_BB.xlsx) · [Code](experiments/benchmark/R195/) |
| [R194 · Error review](research/R194.md) | Among 100 selected misses, 78 had at least half the defect within the top 1% of map responses. These selected examples cannot estimate a population error rate. | [Paired observations](research/results/R194/pairs.csv) · [Ranks](research/results/R194/scores.csv) |
| [R187–193 · Audit and reinspection](research/R187-R193.md) | Deferring questions saved 82 of 1,586 labels across 89 audits with identical decisions. Neither change yielded a net gain at a fixed review capacity. The next 448-image batch remains unevaluated. | [Tables](research/results/R187-R193/) · [Verification](scripts/repro/verify_r187_r193.py) |
| [R181 · Later spruce batch](research/R181.md) | Only two of 64 boards failed grading. Each compared deployment hit one of 35 review positions across five references. | [Separate results](research/results/transfer/wood_validation.csv) |

The [earlier PCA benchmark](docs/tables/T1_big_table.md) stays available. BB and R10 remain frozen. Earlier development examples overlap with the public benchmarks, so this evaluation cannot establish performance on unseen products.

## Findings at a glance

| Setting | Evidence | Scope |
|---|---|---|
| [Finite audits](research/PROGRESS.md) | 13 approvals on 75 historical batches. Exact asks for 1,312 labels versus 1,445 with Count. | The continuous relaxation needs only six more labels. |
| [Transfer to new parts](research/R181.md) | One of five changes passes again on 448 disjoint images. | No additional top-decile detections. |
| [Merging with audit answers](research/R182-R185.md) | The certified pair margin improves over the best of five fixed merges on 26 of 30 changed queues. | Gains concentrate on already queried examples. |

[Merge solver](experiments/decision/) · [Evidence](research/results/decision/) · [Verification](scripts/repro/verify_decision.py)

[Localization on disjoint Valeo images](research/results/transfer/localization.csv)

## Auditing detector upgrades

[Cross-batch validation](research/R181.md) · [Evidence and limitations](research/PROGRESS.md) · [R19–180 code and tables](research/ROUNDS.md)

R180 used 320 images across three product views, with five separate one-reference runs per view. Of ten batches, four were approved, two feasible upgrades were missed and no false approval was observed. The simpler audit selected the same actions. Image AUROC improved in two views, but the original detector already filled all 165 review slots with defects. Recall remained 18.86%. These are within-batch findings. Run `python -B scripts/repro/verify_upgrade.py` to reconcile the archived counts and costs.

## Early studies through R18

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
