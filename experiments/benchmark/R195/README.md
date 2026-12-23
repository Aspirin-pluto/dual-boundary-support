# R195 · Frozen BB for the four-dataset benchmark

[Protocol and progress](../../../research/R195.md) · [Frozen detector](../../frozen_detector/sources/README.md)

This release covers split construction, the score and map calculations, cache replay and evaluation. It omits cluster orchestration, data, model files and feature caches. The tests use synthetic arrays. They verify implementation properties only. Rebuilding all native RGB features still requires integrating the frozen workflow in an isolated environment.

## Check the implementation

From this directory, use Python 3.11+ with NumPy, SciPy, scikit-learn, Pillow and OpenCV. Keep assertions enabled throughout.

```bash
python -B check_sources.py
python -B test_eval_bb.py
python -B test_replay.py
```

The first check verifies six archived source digests and the variable-size adaptations. The tests check component weighting, ties, AP versus trapezoidal AUPR, shortlist equivalence, a constant-map fusion example and rejection of a modified score file.

## Build anonymous inputs

Use a fresh private directory outside the checkout. Set `CODE` to the absolute path of this directory, `DATA` to the trusted ZIP root and `R195_VISA` to the uncompressed VisA TAR. The three ZIP names, prefixes and counts are in [manifest_mv.py](manifest_mv.py). The script can recover missing extracted files from those ZIPs. The [VisA reader](manifest_visa.py) verifies the official 1cls split by SHA-256.

```bash
export R195_VISA
python -B "$CODE/manifest_mv.py" --data "$DATA"
python -B "$CODE/manifest_visa.py"
python -B "$CODE/prepare.py"
```

Keep `private/` on the evaluation side. Each `jobs/<id>/` contains a hash manifest, five training supports and the full test split of one category. The constant `impeller` key is a legacy slot name shared by every category. Five independent predictions each use **one** support. Seeds 42–46 select distinct supports. Byte and decoded RGB checks exclude support–query collisions. Repeated queries in the official test distribution stay in place.

## Reconstruct or replay a category

* [light.py](light.py) uses the [R11 CPU encoder](../../single_reference/R11/small_cpu.py) and [spatial.py](spatial.py) to produce `light.npy` with shape (5, 3, N, 1024). Provide the verified S weights in the location expected by R11 and pass the absolute anonymous job directory as the only argument.
* [giant.py](giant.py) computes the blocked 48 × 48 maps on a single allocated GPU. It checks the three files in `R195_GIANT_WEIGHTS`. The caller sets the allocated device UUID, query count `N95`, and output `R195_GIANT` to the job's `giant_block.npy`. Run from the anonymous job directory. The two encoders require PyTorch, with torchvision and Transformers for Giant.
* [native66.py](native66.py) records Base, Free and bias after checking Guard parity. It is a worker inside the prepared frozen workflow. Its import paths, R66 staging tree and compiled modules must come from that environment. [check_sources.py](check_sources.py) documents the count patches. Retain each chunk before cleanup, with its manifest at `native_<offset>/inputs/impeller/selected.sha256` and its `done.json` plus `ref0.npz` through `ref4.npz` under `native_<offset>/native/impeller/`. See [spans](replay.py) for chunk sizes.
* [combine.py](combine.py) fuses the two native maps using the spatially constrained small branch and combines the result with Giant. The image score uses a different readout from the heat map. The top 2,007 pixels contribute to the score. This pooling fraction is independent of the 30% FPR limit for AU-PRO.

With trusted, matched intermediate caches, run the first command in a score-only environment. Transfer sealed predictions back to the private workspace before the last two commands. Set `JOB` to the anonymous ID. The original cluster run may discard intermediate caches after fusion. Its sealed score and map files can start at the second command.

```bash
(cd "jobs/$JOB" && python -B "$CODE/replay.py")
python -B "$CODE/prepare_truth.py" "$JOB"
(cd "jobs/$JOB" && python -B "$CODE/eval_bb.py")
```

[prepare_truth.py](prepare_truth.py) checks manifest and prediction digests before loading masks. It unions nonzero instances on a nearest-neighbor 448 grid and rejects disappearing defects. [eval_bb.py](eval_bb.py) writes five records to `metrics.json`, in percent. Keep the five trials together when averaging by category. Do not rank partial datasets.
