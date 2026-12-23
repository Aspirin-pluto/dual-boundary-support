# 实验路线与证据索引

[R19–180 研究进展](PROGRESS.md) · [R181 跨批验证与 R186 定位](R181.md) · [R182–185 队列交付](R182-R185.md)

## 最新记录

| 轮次 | 结果与状态 | 复核材料 |
|---|---|---|
| R195 | [冻结 BB 的四数据集评测](R195.md) | [进度及大表](../docs/tables/Table_1_BB.md) · [逐类状态](results/R195/classes.csv) |
| R194 | [百对错例与复核分界](R194.md) | [编号、参考、假设](results/R194/pairs.csv) · [五次排名](results/R194/scores.csv) |
| R187–193 | [审核成本、换批收益及后续批次状态](R187-R193.md) | [逐轮记录](results/R187-R193/) · [成本曲线](results/R187-R193/R193/B.csv) |

[主页](../README.md) · [数值对照](RESULTS.md) · [评估协议](PROTOCOL.md) · [审核实验](REVIEW.md) · [实现](../experiments/README.md)

## 一条研究线索

正常样本很少时，哪些信息能补足正常变化？早期先在边界附近合成支持点，再与相同数量的原始锚点比较。合成没有占优，研究重心转向直接利用正常参考图和待测图。随后出现两个不同问题。局部借用可以改善正常区域的重建，也可能压低缺陷响应。即使定位正确，少量异常像素也未必能改变整图排序。

### 早期实验与大表

| 阶段 | 核心对照 | 阅读入口 |
|---|---|---|
| C1、C1b、ViT-B | 固定支持数量，改变几何关系和骨干 | [三种子](../docs/C1_SEEDS.md) · [靠近决策边界](../docs/C1B.md) · [ViT-B](../docs/VITB.md) |
| P1、P2、C2、v6 | 单双侧、边界度量、异常污染剂量、冻结条件化 | [P1](../docs/P1.md) · [P2](../docs/P2.md) · [C2](../docs/C2.md) · [v6](../docs/v6.md) |
| 官方基线与 T1 | 文献值、官方复跑、项目固定配置分别记录 | [主表](../docs/tables/T1_big_table.md) · [实验协议](../docs/LEADERBOARD_PROTOCOL.md) · [旧版对照](../docs/LEADERBOARD.md) |
| 全局与局部子空间 | 27 类、3 个种子，区分相对全局和相对局部的收益 | [主比较](results/glsf/means.json) · [探索记录](results/glsf/pilot_sweep.csv) · [源码](../experiments/local_subspace/) |
| 冻结检测器与审核 | 冻结检测器 Guard，独立评估判断新方法是否值得采用的成本 | [冻结实现](../experiments/frozen_detector/) · [R9–R10](REVIEW.md) |

原始记录有两套编号。**R12 是早期冻结检测器的版本名**，后续表中写作 Guard。R9–R10 是审核研究中的轮次。R11 标记重新开始的检测器实验，后续沿用原始编号 R13–R18。历史记录中的早期探索仅在有可发布证据时单列，避免把不同研究的轮次拼成连续的复现实验。

### 单参考检测

| 轮次与计划 | 这轮检验了什么 | 保留下来的判断 | 明细 |
|:--|:--|:--|:--|
| [R11 开发](rounds/R11-development.md) · [复查计划](rounds/R11-confirm-plan.md) | Free 热图配合浅、深层整图证据 | SmallBoth 改善整图排名，定位与 Free 完全一致 | [三类复查](rounds/R11-replication.md) · [消融](results/R11/analysis/) |
| [R13 计划](rounds/R13-plan.md) | 撤销部分借用与直接平均 | 开发组 Mean 的整图收益约 91% 来自大米。等量回填已解释大部分定位变化 | [结果](rounds/R13.md) · [数据](results/R13/) |
| [R14 计划](rounds/R14-plan.md) | 按相对排名恢复响应 | Mean 在新增四类失利。RankGap 的低误报定位低于等量对照 | [结果](rounds/R14.md) · [数据](results/R14/) |
| [R15 计划](rounds/R15-plan.md) | 用连续高分路径限制供体选择 | 连通路径在历史三类退步，简单端点约束仍有竞争力 | [复查](rounds/R15-replication.md) · [结果](rounds/R15.md) · [数据](results/R15/) |
| [R16 计划](rounds/R16-plan.md) | 同一小片区域能否重复占据近邻 | 空间去重提升小模型定位，整图融合均值略降 | [结果](rounds/R16.md) · [数据](results/R16/) |
| [R17 计划](rounds/R17-plan.md) | 将小模型去重证据转移到完整热图 | 三组平均定位均提高。相对等量恢复的附加收益较小 | [结果](rounds/R17.md) · [数据](results/R17/) |
| [R18 计划](rounds/R18-plan.md) | 控制同图供体数量和恢复总量 | 分层对照与去重的定位差值区间跨零。尚不能确认位置具有稳定独立贡献 | [结果](rounds/R18.md) · [数据](results/R18/) |

![近邻重复占位的机制诊断](figures/overlap.png)

上图使用掩码作事后分区。相邻供体都被选中，也可能是正常纹理重复。只凭占位比例无法判断错误重建。

## R18 时预设的后续检验

先固定可靠性规则和读出方式，再打开未参与设计的产品。比较单独大模型、固定 SmallBoth、等量回填与随机回填。若空间选择不能稳定超过等量对照，或整图提升仅来自个别产品，就保留更简单的方案。继续分别汇报最差参考、背景误报和额外耗时。审核机制保持冻结。
