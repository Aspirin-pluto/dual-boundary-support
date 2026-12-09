# 大表（leaderboard）采集规程 v1

导师要求：近三年顶会方法在标准数据集上的官方数字，汇成一张表，作为我们方法的“靶子”。
本文件先锁定口径，再填数字——口径不先定死，表就没有意义。

## 1. 数据集（四个，导师指定）

| 数据集 | 类别数 | 划分 | 说明 |
|---|---|---|---|
| MVTec-AD | 15（10 物体 + 5 纹理） | 官方 1-class 划分 | 该方向事实标准，2024 年后 image AUROC 已接近饱和 |
| VisA | 12 | 官方 1-class 划分 | 多物体、缺陷更小，区分度高于 MVTec |
| BTAD | 3（01/02/03） | 官方划分 | 工业件，样本少，常被用作跨数据集泛化 |
| MPDD | 6 | 官方划分 | 金属件、光照变化大，2023 年后常见 |

指标：image AUROC、pixel AUROC、AUPRO（有三项填三项，缺项留空）。BTAD/MPDD 多数论文只报 image/pixel AUROC。

## 2. 赛道（先分层，再排名）

论文的监督设定差别太大，混在一张表里排名会得出错误结论，因此表内按 `track` 分块：

- `full`：用该类全部正常训练图训练（PatchCore、EfficientAD、Dinomaly……）
- `few`：K-shot（K=1/2/4），我们目前在这一档
- `zero`：零样本，不看目标类任何图（WinCLIP、AnomalyCLIP）
- `1shot`：few 的特例，单列出来，因为这是我们直接对标的一档

**主赛道 = 1-shot。** 全监督赛道只作参考列，理由：MVTec 全监督已饱和到 99+，一周内无法 beat；而 1-shot 的 SOTA 在 96–97 区间，差距可打。

## 3. 每行必须带的元数据

`method, venue, year, track, backbone, shot, source_url, source_locator, code_url, numbers_official, verified`

- `source_locator`：论文第几张表/第几节，例：`Table 2, row "PatchCore"`。
- `code_url`：官方 repo；找不到就写 `none`——A1 要求每篇都查过代码。
- `numbers_official`：`true` 表示数字来自论文原文；`false` 表示来自二手综述或我们复现，必须备注。
- `verified`：我是否亲自打开过该页并核对（true/false）。

**铁律：没有 `source_url` + `source_locator` 的数字不进表。宁可空着。**

## 4. 判定阈值（预先写死，避免事后自欺）

同一 track、同一数据集、同一指标：

1. **beat 大多数**：超过表中 **≥70%** 已报告该指标的方法；
2. **幅度**：image AUROC ≥ 次优 +0.1 pt，pixel AUROC/AUPRO ≥ 次优 +0.05 pt（导师原话“高出零点几个点”）；
3. **覆盖面**：4 个数据集中至少 3 个成立，且 12 个指标里至少 8 个不劣于次优；
4. **成本约束**：我们的方法不更新 backbone 参数（否则比的是训练预算，不是方法）。

达不到就是“可比”，不叫 beat，报告里也必须写“可比”。

## 5. 我们自己的行怎么填（关键）

已发表数字用的是**全套类别平均**（MVTec 15 类、VisA 12 类），而我们此前的 8 类 × 3 seed 是自定协议，
**不能直接与表中数字并列**。因此我们自己的行必须重跑：

```bash
python scripts/repro/run_c1.py --dataset mvtec --shot 1 --classes all --arms v7,v5 --seed 0
python scripts/repro/run_c1.py --dataset visa  --shot 1 --classes all --arms v7,v5 --seed 0
```

在重跑完成前，表中我们那一行标 `pending`，不填数字。

## 6. 缺口分析（表填完自动生成）

`scripts/repro/render_leaderboard.py` 会输出每个数据集×指标上我们超过了多少比例的方法，
直接回答导师的“我们比他们高还是低”。

## 7. 时间表

| 日期 | 交付 |
|---|---|
| 12-09 | 口径锁定（本文件）+ 表骨架 + 首批 6 行 |
| 12-10 | full 赛道 ≥15 行、few/zero 赛道 ≥8 行 |
| 12-11 | 补 BTAD/MPDD 列；缺口分析 |
| 12-12 起 | 按缺口改方法，跑 4 数据集完整评测 |
