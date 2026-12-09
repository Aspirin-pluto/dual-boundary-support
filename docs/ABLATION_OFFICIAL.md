# 官方管线消融（MVTec AD，1-shot，res 448）

目标：回答"官方 SubspaceAD 的 1-shot 读数里，哪些因素是真正起作用的"，而不是只报一个总分。
所有数字来自 `runs/baselines/subspacead_1shot_res448mvtec_*.csv`（官方 main.py 输出，15 类 + Average），
可用 `python scripts/repro/summarize_ablation.py --baseline <基准.csv> <其他.csv>...` 一键重算。

## 基准

| 编号 | 配置 | image AUROC | pixel AUROC | AU-PRO | Δimage |
|---|---|---|---|---|---|
| L8-aug7（基准） | layers -1..-8，aug 7 份（official aug_count=7） | 0.9703 | 0.9694 | 0.9316 | — |
| L4-aug7 | layers -1..-4，aug 7 份 | 待填 | 待填 | 待填 | 待填 |
| L12-aug7 | layers -1..-12，aug 7 份 | 待填 | 待填 | 待填 | 待填 |
| L8-aug0 | layers -1..-8，不做增强 | 待填 | 待填 | 待填 | 待填 |

## 读法（先写死判定规则，防止事后解释）

1. **层带宽**：若 L4 与 L8 差距 ≤0.3 分，说明深层语义带已足够，浅层纹理在本设定下不提供额外信息；
   若 L12 明显低于 L8，说明过多层把噪声带进来（论文可写"层带存在最优宽度"）。
2. **增强**：若 L8-aug0 与 L8-aug7 差距 ≤0.5 分，说明该任务上增强收益有限（与官方在 ViT-L 上的结论对照）；
   若差距 >1 分，则增强是主要贡献，ours 行必须同口径（aug 7）才有可比性。
3. 任何一格 Δ 为负且 |Δ|>1 分，都要在正文如实报告，不允许只挑涨的说。

## 与 ours 行的关系

ours 行（官方管线 + 配对支持，`docs/OFFICIAL_SUPPORTS.md`）在 MVTec 为 96.87 / 96.94，与基准 97.03 相差 -0.16 分，
属"支持点不改变冻结基座"的证据；本节消融只解释基座内部的敏感度，不参与 ours 的加减。
