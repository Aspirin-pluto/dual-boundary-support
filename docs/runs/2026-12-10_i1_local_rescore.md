# I1 局部 Mahalanobis —— smoke 结果（负）

- 日期：2026-12-10
- 代码：`scripts/repro/pca_1shot_local.py`（本 commit 新增）
- 配置：ViT-B/14-reg4 @448；1 张正常参考图（无 30 视图增强）；PCA ev=0.99；残差 PCA r=16；kNN=20；ridge λ=1e-2（相对）。
- 数据：MVTec 15 类索引 `data/index/mvtec.json`；类别 bottle（83 test）、capsule（132 test）。
- 对照：同一特征、同一子空间，唯一变量是打分函数。

| 类别 | base pixel AUROC | local（替换） | comb（base×√local） |
|---|---|---|---|
| bottle | 0.9745 | 0.7986 | 0.9516 |
| capsule | 0.9771 | 0.7997 | 0.9544 |
| 平均 | 0.9758 | 0.7992（−17.7） | 0.9530（−2.3） |

早期版本（λ=1e-3 绝对、r=32、k=10）：local 0.9398（−3.6）、comb 0.9715（−0.4）——λ 压过协方差，退化为“残差范数缩放”，没有真实局部效应。

**判定：I1 失败（负结果）。** 局部协方差归一化会把“孤立的正常边界 patch”放大成假阳性；PCA 残差范数本身的量级信号更强，“方向似然”没有增量。与 supports 零增益一致：强 1-shot 基线上，边界再刻画没有免费午餐。不扩大实验。
