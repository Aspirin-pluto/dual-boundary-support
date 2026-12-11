# AnomalyDINO on MPDD：本地复跑记录（2026-12-11）

## 为什么跑

五个 1-shot 基线里，AnomalyDINO 的 MPDD 三格原文未报告；老师要求"尽量在合理情况下把基线补齐"。
用官方代码在本仓数据集上复跑，结果标 `†`，不进 Average。

## 数据

MPDD 原始布局不是 MVTec 格式：`test/<defect>/*.png`、`test_good/*.png`、`ground_truth/<defect>/<stem>_mask.png`。
脚本 `scripts/repro/prepare_mpdd.py` 建 MVTec 格式硬链接树 `data/mpdd_mvtec/<class>/{train/good,test/good,test/<defect>,ground_truth/<defect>}`，
不复制、不改原树；类别：bracket_black/bracket_brown/bracket_white/connector/metal_plate/tubes。

## 命令

```bat
cd third_party\AnomalyDINO
python run_anomalydino.py --dataset_name MPDD --data_root ..\..\data\mpdd_mvtec ^
  --model_name dinov2_vits14 --resolution 672 --shots 1 --preprocess agnostic --faiss_on_cpu
```

## 结果（6 类均值，seed=0）

| image AUROC | image AP | pixel AUROC | pixel AU-PRO |
|---|---|---|---|
| 74.49 | 75.78 | 96.44 | 90.40 |

- 逐类 image AUROC 很低（bracket_black 0.578、bracket_brown 0.498），与 SubspaceAD 官方代码在同一 MPDD 树上跑出的
  image 64.9 属同一现象：MPDD 的 `test_good` 与 `train_good` 在 1-shot 下有域偏移，image 分数接近随机。
- 因此本行在 T1 表里只作"补格子"用途，**不参与 Average**，也不用于任何排名结论。

## Windows bug 与修复

评测阶段 `read_tiff` 报 `IOError: Found multiple files with a TIFF extension`：
NTFS 大小写不敏感，`.tiff` 与 `.TIFF` 被 `os.path.exists` 同时判真。
修复：`src/post_eval.py:read_tiff` 在收集路径后按 `os.path.normcase(os.path.abspath(p))` 去重再判数量。
`third_party/` 在 .gitignore 里，修复以本记录为准；如需复现，按上面一行改即可。
