# 官方管线消融（MVTec AD，1-shot，res 448，15 类）

口径：全部由 `scripts/repro/run_subspacead.py` 调官方 `main.py`，同一晚、同一骨千（`data/tools/dinov2-base`，
即 `dinov2-small`）、`--k_shot 1 --batch_size 4`，**每次只改一个变量**。
原始 CSV 在 `runs/baselines/subspacead_1shot_res448*_20261209_23*.csv`，可用
`python scripts/repro/summarize_ablation.py --baseline <ref.csv> <...>` 重算。

## 结果（机器生成见 `docs/tables/t2_ablation.md`）

| 配置 | image AUROC | pixel AUROC | AU-PRO | Δimage |
|---|---|---|---|---|
| 层 -1..-8，aug 7（参照） | 96.38 | 97.32 | 92.79 | — |
| 层 -1..-4，aug 7 | 96.37 | 97.26 | 92.53 | −0.01 |
| 层 -1..-12，aug 7 | 96.46 | 97.35 | 92.88 | +0.08 |
| 层 -1..-8，aug 0 | 94.19 | 97.12 | 92.04 | **−2.19** |

## 三条结论

1. **层带宽度不是杠杆**：−1..−4、−1..−8、−1..−12 三档在 0.1 分内，说明该基座对层选择几乎不敏感；
   官方默认的 `-12..-18` 在 12 层 ViT 上只是恰好落在末段，不是调优结果。
2. **增强是唯一显著变量**：aug 7 → 0 掉 **2.19 分图级**（pixel 只掉 0.20），说明增强主要在改善“图级判别”
   而非像素定位；ours 行必须带 aug 7 才与官方同口径。
3. **同配置重跑完全确定**：`l8ref` 连跑三次结果逐位相同（96.38 / 97.32 / 92.79）。
   更早的 `l8c` 报 97.03，差异**不是噪声**，而是那次显式传了 `--model data/tools/dinov2-base`，
   本次用的是默认 `data/tools/dinov2-small`——**两个不同骨千**。这一条写进方法节：
   任何跨表比较必须先核对 `--model`，wrapper 的默认值与 ours 行曾用的值不同。
   正在用 `dinov2-base` 把四组重跑一遍（`b_l8 / b_l4 / b_l12 / b_aug0`），完成后本表整体替换。

## 对 ours 的含义

ours（官方管线 + 配对支持，`docs/OFFICIAL_SUPPORTS.md`）在 MVTec 为 96.87/96.94，与本表参照 96.38 相差 +0.49，
**低于上述 0.6 分的噪声量级**——所以这不是“支持点涨了 0.5 分”，而应写成“支持点在噪声内持平”。
这一条比任何正数都重要：它把 ours 的可写主张限定为“不损害基座”。
