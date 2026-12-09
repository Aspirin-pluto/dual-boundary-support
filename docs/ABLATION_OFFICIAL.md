# 官方管线消融（MVTec AD，1-shot，res 448，15 类，DINOv2-base）

口径：全部由 `scripts/repro/run_subspacead.py` 调官方 `main.py`，**同一晚、同一骨千 `data/tools/dinov2-base`**、
`--k_shot 1 --batch_size 4 --image_res 448`，每次只改一个变量。
原始 CSV：`runs/baselines/subspacead_1shot_res448_b_*_20261209_23*.csv`（`b_l8` / `b_l4` / `b_l12` / `b_aug0`）。
机器生成的表格见 `docs/tables/t2_ablation.md`，可用
`python scripts/repro/summarize_ablation.py --baseline runs/baselines/...b_l8....csv <其余三份>` 复算。

## 结果

| 配置 | image AUROC | pixel AUROC | AU-PRO | Δimage |
|---|---|---|---|---|
| 层 -1..-8，aug 7（参照） | **97.03** | 96.94 | 93.16 | — |
| 层 -1..-4，aug 7 | 96.87 | 96.81 | 92.89 | −0.16 |
| 层 -1..-12，aug 7 | 97.06 | 96.98 | 93.20 | +0.03 |
| 层 -1..-8，aug 0 | 94.71 | 96.73 | 92.60 | **−2.32** |

## 三条结论

1. **层带不是杠杆**：−1..−4、−1..−8、−1..−12 三档落在 0.16 分以内。官方默认的 `-12..-18`
   在 12 层 ViT 上只是恰好落在末段，不是调优出来的最优带。
2. **增强是唯一显著变量**：aug 7 → 0 掉 **2.32 分图级**、0.21 分像素，说明 7 份增强主要在改善图级判别，
   而不是像素定位；ours 行必须带 aug 7 才与官方同口径。
3. **骨千比所有旋钮都重要**：同一套代码把 `--model` 从 `dinov2-small` 换成 `dinov2-base`，
   图级从 96.38 → 97.03（**+0.65**），大于任何层带差异。

## 一条流程事故（已修，写进方法节）

早期 `l8c` 与后来的 `l8ref` 差 0.65 分，一度被当成“重跑噪声”。三次重跑逐位相同（96.38×3）证明管线是确定性的；
真正原因是 wrapper 的 `--model` 默认值（`dinov2-small`）与那次显式传的 `dinov2-base` 不同。
规则：**任何跨表比较先核对 `--model` 与 `--aug_count`**，两者都必须写进表注。

## 对 ours 的含义

ours（官方管线 + 配对支持，`docs/OFFICIAL_SUPPORTS.md`）MVTec 为 96.87 / 96.94，与本表参照 97.03 差 **−0.16**。
在确定性管线 + 同骨千下，这个差值就是“支持点置换锚点”的净代价：**可写的主张是“不损害基座”**，
不能写成“支持点带来增益”。这一句是当前全部实验能支撑的最强措辞。
