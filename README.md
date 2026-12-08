# 双侧边界支持合成：一次系统的负结果与可复现协议

**Dual-Sided Boundary Support Synthesis: A Negative Result and a Reproducibility Protocol**

本仓是 ICMR 2027 投稿的实验部分，包含代码、配置、证据快照与全部负结果。

## 摘要

视觉异常检测中的一类常见做法，是在正常原型与异常样本之间合成"困难的"特征支持，用于训练判别器（见导师审计稿 §5）。这类做法在近年的边界合成与伪异常工作中被反复采用，但它相对于"直接使用锚点"是否真的更强，缺少等预算的对照。

我们在一个统一的 1-shot 协议下做了这个对照：冻结 DINOv2 特征，两个骨干（ViT-S/14、ViT-B/14），VisA 的 4 个类别，四个臂的支持数量、训练目标、训练步数与参数量完全一致（每臂 2316 个支持）。结果显示：

- 合成支持一致劣于直接锚点：0.8229 vs 0.7477（ViT-S）、0.8714 vs 0.6723（ViT-B）；
- 差距随骨干容量放大约 2.6 倍（Δ 0.0753 → 0.1991）；
- 把支持贴到判别器的决策边界上（0.4388）或在推理期做支持条件化（0.6138）都不能挽回；
- 同预算下，真实配对与打乱配对无显著差别，说明配对几何本身没有带来可用信息。

据此我们认为：在被显式验证之前，"合成"不应被默认视为比"直接使用锚点"更强的机制。所有数字都可由本仓的 `configs/`、`docs/runs/` 中的证据 JSON 与对应 commit 复算。

## 1. 研究问题与假设

审计稿 §5 提出的机制是：从高置信的正常与异常锚点出发，沿一条共享路径合成两侧的困难支持，训练稠密判别器 $f$，再在目标域上使用。该机制隐含两个假设：

- **H1（合成假设）**：在同等预算下，合成得到的支持比原始锚点更能刻画决策边界，因而提升 $f$ 的定位精度。
- **H2（配对假设）**：正常锚点与异常锚点之间的配对关系（局部几何、共享路径）提供了单侧锚点没有的信息。

本文的四个实验（C1、C1b、v6、C2）直接检验 H1，P1/P1b 检验 H2 的必要条件，P2 检验 $f$ 是否真的在边界带上优于记忆读出。全部实验在假设被拒绝时同样报告。

## 2. 主结果（C1）

设置：1-shot，四个臂等预算，每臂 2316 个支持；ViT-S/14 与 ViT-B/14 各一次。

| 臂 | 支持的来源 | ViT-S/14 pixel AUROC | ViT-B/14 pixel AUROC |
|---|---|---|---|
| v7 direct | 直接使用锚点 | **0.8229** | **0.8714** |
| v5line line | 朝对方类的均值移动 | 0.8018 | 0.7739 |
| v5shuffle shuffle | 配对后打乱伙伴 | 0.7490 | 0.6348 |
| v5 paired | 配对锚点之间插值 | 0.7477 | 0.6723 |

图 1 与图 2 分别给出四个臂的几何关系与污染剂量-反应曲线。

## 3. 全部实验

| ID | 检验的问题 | 关键数字 | 结论 | 证据 |
|---|---|---|---|---|
| C1 | 合成支持是否优于直接锚点（等预算） | 0.8229 / 0.7477（S）；0.8714 / 0.6723（B） | 否，且容量越大差距越大 | `c1_round1.json` `c1_vitb.json` |
| C1b | 把支持贴到 $f_0$ 的决策边界上是否更好 | 0.4388；62.6% 的配对因路径不跨界被丢弃 | 否 | `c1b_round1.json` |
| P1 | 异常侧是否提供正常侧没有的信息 | abn_heavy 0.9018 / both 0.8569 / norm_heavy 0.6973 | 未分离（混入信息量） | `p1_round1.json` |
| P1b | 异常侧增益是否只是重复采样 | abn_dup400 0.9173 ≥ abn_heavy 0.9018 | 覆盖度假说被否 | `p1_dup_control.json` |
| P2 | 学到的 $f$ 是否在边界带优于记忆读出 | 边界带 AUROC：memory 0.5497 / $f$ 0.5096；融合在总面积上反超 0.8499 / 0.7980 | 部分：只在平坦区域占优 | `p2_metric.json` |
| C2 | 假异常锚点污染到什么程度致命 | 0.8381 → 0.7713 → 0.7819（0/25/50%）；image AUROC 反向上升 0.5522 → 0.6119 | 部分：缓慢单调损伤，图级指标会误导 | `c2_contam.json` |
| v6 | 推理期冻结支持条件化是否可行 | 0.6138 vs 记忆读出 0.8000；cashew 98% 的配对起点已跨界 | 否 | `v6.json` |
| 基座 | 1-shot 记忆读出的水平 | image AUROC 0.8015，pixel 0.9298 | 基线可用 | `fewshot_k1_shotonly.json` |
| 探针 | 配对歧义是否预示边界不确定性 | 控制缺陷面积后 ρ ≈ −0.03；面积与边界误差 \|ρ\| ≈ 0.77 | 否 | `p1_probe2.json` |

## 4. 快速开始

```bash
# 环境（conda, python 3.11）
conda env create -f environment.yml && conda activate dbnd
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 自测（不需要 GPU、不需要数据）
python tests/test_metrics.py && python tests/test_anchor.py

# 复算本仓的每一张表与两张图
python scripts/repro/make_tables.py && python scripts/repro/make_figures.py
```

复现主实验（需要 VisA 与 GPU，约 40 分钟/骨干）：

```bash
python scripts/make_index.py --dataset visa --root D:/data --out data/index/visa_1cls.json
python scripts/repro/run_c1.py --model vit_small_patch14_dinov2.lvd142m --out runs/c1/c1_round1.json
python scripts/repro/run_c1.py --model vit_base_patch14_dinov2.lvd142m  --out runs/c1_vitb/c1_vitb.json
python scripts/repro/make_tables.py
```

## 5. 目录

```
src/                指标、冻结骨干、记忆读出、锚点与配对、局部几何、预测器
scripts/
  make_index.py     数据集 → 统一索引（唯一需要数据的入口）
  repro/            论文数字的生产线：run_c1/c1b/p1/p2/c2/v6 + make_tables + make_figures
  dev/              诊断与冒烟（diag_scores、smoke_encoder），不产生论文数字
configs/            一个实验一份配置（由运行参数固化）
tests/              纯 assert 的测试，pytest 与 python tests/*.py 均可运行
docs/               TABLES.md（生成）、results.csv（生成）、各实验记录、runs/ 证据快照
runs/               运行输出，不入库
```

## 6. 可复现约定

1. 每个实验对应一份 `configs/<id>.json` 与一次 commit；
2. 运行输出写入 `runs/`（不入库），冻结的证据快照保存在 `docs/runs/`（入库，80 KB）；
3. `docs/TABLES.md` 与 `docs/results.csv` 由 `scripts/repro/make_tables.py` 生成，包含生成时间、commit 与每个源 JSON 的 sha256；
4. CI 执行 `make_tables.py --check`，表与证据不一致时失败，防止手工改数。

## 7. 负结果与限制

- 配对歧义不预示边界不确定性：控制缺陷面积后 ρ ≈ −0.03。
- 合成支持不优于直接锚点：三次独立实现（v5、C1b、v6）、两个骨干同向。
- 可靠性筛选不能去掉污染：c25filt 0.7618 < c25 0.7713，c50filt 0.7671 < c50 0.7819。
- 污染下图级 image AUROC 反而上升（0.5522 → 0.6119），不能作为鲁棒性证据。

本仓结论限定在"冻结特征 + 1-shot + 稠密像素 AUROC"的设定内，涉及 4 个 VisA 类别、单数据集、单 seed；尚缺官方实现的端到端对照（anomalib PatchCore、SimpleNet、GLASS）。不外推到"任何合成方法都无效"。

## 8. 时间线

- 2026-12-08：本文 8 个实验完成
- 2026-12-20：论文成型判定（8 类 × 3 seed、官方基线、P1 干净对照）
- 2026-12-31：实验冻结
- 2027-01-31：ICMR 2027 截稿（AoE）

## 9. 许可与引用

MIT，见 [LICENSE](LICENSE)；引用信息见 [CITATION.cff](CITATION.cff)。数据集不随仓分发：VisA 见 <https://github.com/amazon-science/spot-diff>。
