| Variant | Track | MVTec I | MVTec P | VisA I | VisA P | BTAD I | Note |
|---|---|---|---|---|---|---|---|
| ours (SubspaceAD baseline, l8; aug7 MVTec / aug0 VisA) | 1shot/1 | 97.0 | 96.9 | 88.5 | 98.0 | 92.4 | official VisA layout (prepare_visa.py, 2162 test imgs); was  |
| ours (SubspaceAD + paired supports, l8 aug7) | 1shot/1 | 97.0 | 97.6 | 87.5 | 97.6 | -- | official VisA layout; supports change +0.04 image / 0.00 pix |
| ours (memory readout, ViT-S) | 1shot/1 | 77.7 | 86.9 | -- | -- | -- | frozen-memory baseline, superseded by the official-pipeline  |
