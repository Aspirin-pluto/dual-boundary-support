# 配置选择的验证协议（预注册）

问题：`aug 0` 在 VisA 全测试集上比 `aug 7` 高 1.08 分、在 MVTec 上低 2.32 分。若直接按"哪边高用哪边"，
就是在测试集上选配置——审稿人一问就破。本协议先写死规则，再执行。

## 1. 切分

- 对每个类别，把**测试集**按文件名排序后一分为二：偶数索引 → 验证半（val half），奇数索引 → 报告半（test half）。
- 脚本：`scripts/repro/make_holdout.py`（硬链接，不复制、不改原树）。
- 产物：`data/mvtec_valhalf`（15 类，884 张）、`data/visa_valhalf`（12 类，1082 张）。
- `train/`、`ground_truth/` 归属规则：训练图全保留（1-shot 参考图从 `train/good` 抽，种子固定），
  掩码全保留（掉一半测试图后多余的掩码不影响评测）。

## 2. 选择规则（写死）

1. 只允许在 **val half** 上比较超参：`aug ∈ {0, 7}`、`layers ∈ {-1..-8, -1..-4}`。
2. 判定阈值：val half 上 image AUROC 差 ≥ 0.5 分才允许切换；< 0.5 分视为噪声，**保持官方默认（aug 7）**。
3. 选定后在**报告半**上跑一次，作为论文数字；全测试集数字只作参考行，不得用于选择。
4. 每个候选配置只允许看一次 val half 结果；不允许反复试到"好看"为止。

## 3. 本轮正在跑的四次评测（val half）

| # | 数据集 | 配置 |
|---|---|---|
| 1 | MVTec val half | layers -1..-8, aug 7 |
| 2 | MVTec val half | layers -1..-8, aug 0 |
| 3 | VisA val half | layers -1..-8, aug 7 |
| 4 | VisA val half | layers -1..-8, aug 0 |

## 4. 预期的三种结局与对应写法

- **两数据集都 aug7 胜**：ours 行保持 aug7，正文写"增强在 1-shot 下有正收益"，VisA 的 +1.08 归为测试集波动。
- **两数据集都 aug0 胜**：ours 行改 aug0，正文写"增强对冻结记忆反而有害（多视图把记忆撑散）"，MVTec 的 −2.32 需重新解释。
- **不一致**：按数据集分别选，并在表注写明"selected per dataset on held-out half"——这是最弱但最诚实的写法。

## 5. 与 ours 行数字的关系

`docs/leaderboard.csv` 里 ours 的现有数字（MVTec 97.03、VisA 87.42）是 **full test、aug7**。
若协议判出 aug0，则需在报告半上重跑一遍再改这两格，不能直接搬 full test 的 aug0 数字。
