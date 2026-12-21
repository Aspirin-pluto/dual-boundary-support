# 双侧边界支持合成：一次系统的负结果与可复现协议

**Dual-Sided Boundary Support Synthesis: A Negative Result and a Reproducibility Protocol**

> 此页保留早期实验的研究问题和对照。当前结果见[项目主页](../README.md)，跨阶段数字请按各自协议解读。

## 摘要

视觉异常检测中的一类常见做法，是在正常原型与异常样本之间合成"困难的"特征支持，用于训练判别器。这类做法在近年的边界合成与伪异常工作中被反复采用，但它相对于"直接使用锚点"是否真的更强，缺少等预算的对照。

我们在一个统一的 1-shot 协议下做了这个对照：冻结 DINOv2 ViT-S/14，覆盖 VisA 的 8 个类别、3 个随机种子（配对检验 n = 24），四个臂的支持数量、训练目标、训练步数与参数量完全一致（每臂 2316 个支持）。结果显示：

- 合成支持一致劣于直接锚点：像素 AUROC 0.5215 vs 0.6495（p = 1.7e−12），图级 0.6316 vs 0.6705（p = 2.0e−06）；
- 打乱配对与直接锚点无差别（像素 p = 0.81），说明配对几何本身没有提供可用信息，损失来自"朝决策面推"这一操作；
- 官方 PatchCore（未改代码）在同一 1-shot 协议下为图级 0.791 / 像素 0.956，本仓记忆读出为 0.773 / 0.915，基座未被削弱；
- 支持点位置存在正向效应（朝类别均值 +0.115、朝自身均值收缩 +0.081），但等能量噪声同样 +0.057，与收缩不可区分（+0.024，p = 0.17）：方向性解释不成立，纯收缩亦未被单独证实。

据此我们认为：在被显式验证之前，"合成"不应被默认视为比"直接使用锚点"更强的机制；在三条几何路径之外，真正起作用的可能是支持点的硬度与位移本身。阶段报告见 [`docs/report_stage2.pdf`](report_stage2.pdf)。早期主实验见本仓的 `configs/`、`docs/runs/` 中的证据 JSON 与对应 commit 复算。

## 1. 研究问题与假设

审计稿 §5 提出的机制是：从高置信的正常与异常锚点出发，沿一条共享路径合成两侧的困难支持，训练稠密判别器 $f$，再在目标域上使用。该机制隐含两个假设：

- **H1（合成假设）**：在同等预算下，合成得到的支持比原始锚点更能刻画决策边界，因而提升 $f$ 的定位精度。
- **H2（配对假设）**：正常锚点与异常锚点之间的配对关系（局部几何、共享路径）提供了单侧锚点没有的信息。

本文的四个实验（C1、C1b、v6、C2）直接检验 H1，P1/P1b 检验 H2 的必要条件，P2 检验 $f$ 是否真的在边界带上优于记忆读出。全部实验在假设被拒绝时同样报告。

## 2. 与已有工作的关系

- **边界合成**：PGBL（CVPR 2026）以多原型合成边界邻近的伪异常，ABounD（2025）用对抗扰动的 fence feature 构造边界样本。二者把"合成"当作既定有效的前提，未与"直接使用锚点"做等预算对照。
- **双侧证据**：UniVAD v2（2026）用目标类支持图条件化边界构造，NAGL 同时使用正常与异常参考图像。这些方法依赖目标类参考图；本文的 1-shot 设定只用 K 张正常图，不假定异常参考可用。
- **伪异常合成**：SimpleNet、GLASS 在特征空间加入近分布噪声，不属于本文检验的"锚点间配对路径"。

本文不主张"伪异常合成"或"双侧证据"本身是新概念，只检验其中一个被默认接受的前提：在锚点之间沿配对路径合成困难支持，是否优于直接使用锚点。

## 3. 主结果（C1）

设置：1-shot，四个臂等预算，每臂 2316 个支持；8 个 VisA 类别 × 3 个 seed，配对检验 n=24（同一类别、同一 seed 内配对）。

| 臂 | 支持的来源 | pixel AUROC | image AUROC | pixel AP |
|---|---|---|---|---|
| v7 direct | 直接使用锚点 | 0.6495 ± 0.2481 | **0.6705 ± 0.1093** | 0.1080 ± 0.2090 |
| v5line line | 朝对方类的均值移动 | **0.7644 ± 0.1540** | 0.6562 ± 0.1186 | **0.1134 ± 0.1904** |
| v5shuffle shuffle | 配对后打乱伙伴 | 0.6440 ± 0.2215 | 0.6390 ± 0.1242 | 0.0865 ± 0.1734 |
| v5 paired | 配对锚点之间插值 | 0.5215 ± 0.2488 | 0.6316 ± 0.1092 | 0.0592 ± 0.1363 |

相对直接锚点的配对差（正数 = 直接锚点更好）：

| 臂 | Δpixel AUROC | Δimage AUROC | Δpixel AP |
|---|---|---|---|
| v5line | **−0.1149**（p=1.7e−04） | +0.0143（p=0.046） | −0.0053（p=0.56） |
| v5shuffle | +0.0055（p=0.81） | +0.0314（p=3.5e−04） | +0.0216（p=0.030） |
| v5 | **+0.1280**（p=1.7e−12） | +0.0389（p=2.0e−06） | +0.0488（p=8.2e−03） |

三句话：① 沿配对连线内插**显著有害**（三个指标一致）；② 配对与否几乎无差别（乱配 ≈ 直接锚点）；③ 朝**类别均值方向**移动显著改善像素定位（+0.115），但图级掉 0.014——方向对了，位置错了。详见 `docs/C1_SEEDS.md`。

图 1 与图 2 分别给出四个臂的几何关系与污染剂量-反应曲线。

## 3.5 基座可信度（A2）

官方 PatchCore（`amazon-science/patchcore-inspection`，未改代码）在**相同 1-shot 协议**下：image AUROC **0.791**、pixel AUROC **0.956**；本仓记忆读出为 0.773 / 0.915。图级差 0.018（±2 点内），像素级差 0.041。全训练集官方为 0.922 / 0.987。结论：记忆读出不是被削弱的自实现。详见 `docs/BASELINE_OFFICIAL.md`。

## 3.6 支持点位置的消融（方向 vs 收缩）

朝类均值移动是唯一显著为正的干预。为区分"方向"与"收缩"两种解释，实验前预注册三条对照（`docs/ABLATION.md`）：

- **同距离收缩**（v7shrink）：像素 AUROC 0.7306，相对直接锚点 Δ = +0.0812（p = 1.2e−09，24 组中 23 组为正）；
- **小步长**（v5line@0.15）：0.6860，Δ = +0.0365（p = 1.5e−05）——步长越大越好，与"越远越糟"的收缩预测相反；
- **等能量噪声**（v7jitter，标签不变，2 seed × 8 类，n = 16）：0.7706，Δ = +0.0569（p = 0.027）；与 v7shrink 相差 +0.0238（p = 0.17），不可区分。

判定：方向假说被否定（无方向噪声同样有效），纯收缩假说亦未被单独证实。可保留的结论是"支持点的硬度与位移"，而非任何一条具体几何路径。

## 4. 全部实验

| ID | 检验的问题 | 关键数字 | 结论 | 证据 |
|---|---|---|---|---|
| C1 | 合成支持是否优于直接锚点（等预算） | 8 类×3 seed：v7 0.6495 / v5 0.5215（pixel AUROC，Δ=+0.128，p=1.7e−12）；图级 Δ=+0.039，p=2.0e−06 | 否，三指标一致 | `c1_seeds/seed{0,1,2}.json` |
| C1-line | 朝类别均值方向移动是否更好 | v5line 像素 0.7644 vs 0.6495（Δ=−0.115，p=1.7e−04）；图级 0.6562 vs 0.6705（p=0.046） | 像素更好、图级更差 | `c1_seeds/agg_pixel_auroc.json` |
| C1b | 把支持贴到 $f_0$ 的决策边界上是否更好 | 0.4388；62.6% 的配对因路径不跨界被丢弃 | 否 | `c1b_round1.json` |
| P1 | 异常侧是否提供正常侧没有的信息 | abn_heavy 0.9018 / both 0.8569 / norm_heavy 0.6973 | 未分离（混入信息量） | `p1_round1.json` |
| P1b | 异常侧增益是否只是重复采样 | abn_dup400 0.9173 ≥ abn_heavy 0.9018 | 覆盖度假说被否 | `p1_dup_control.json` |
| P2 | 学到的 $f$ 是否在边界带优于记忆读出 | 边界带 AUROC：memory 0.5497 / $f$ 0.5096；融合在总面积上反超 0.8499 / 0.7980 | 部分：只在平坦区域占优 | `p2_metric.json` |
| C2 | 假异常锚点污染到什么程度致命 | 0.8381 → 0.7713 → 0.7819（0/25/50%）；image AUROC 反向上升 0.5522 → 0.6119 | 部分：缓慢单调损伤，图级指标会误导 | `c2_contam.json` |
| v6 | 推理期冻结支持条件化是否可行 | 0.6138 vs 记忆读出 0.8000；cashew 98% 的配对起点已跨界 | 否 | `v6.json` |
| 基座 | 1-shot 记忆读出的水平 | image AUROC 0.8015，pixel 0.9298 | 基线可用 | `fewshot_k1_shotonly.json` |
| 探针 | 配对歧义是否预示边界不确定性 | 控制缺陷面积后 ρ ≈ −0.03；面积与边界误差 \|ρ\| ≈ 0.77 | 否 | `p1_probe2.json` |

## 5. 快速开始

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

## 6. 目录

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

## 7. 可复现约定

1. 每个实验对应一份 `configs/<id>.json` 与一次 commit；
2. 运行输出写入 `runs/`（不入库），冻结的证据快照保存在 `docs/runs/`（入库，80 KB）；
3. `docs/TABLES.md` 与 `docs/results.csv` 由 `scripts/repro/make_tables.py` 生成，包含生成时间、commit 与每个源 JSON 的 sha256；
4. CI 执行 `make_tables.py --check`，表与证据不一致时失败，防止手工改数。

## 8. 负结果与限制

- 配对歧义不预示边界不确定性：控制缺陷面积后 ρ ≈ −0.03。
- 合成支持不优于直接锚点：三次独立实现（v5、C1b、v6）、两个骨干同向。
- 可靠性筛选不能去掉污染：c25filt 0.7618 < c25 0.7713，c50filt 0.7671 < c50 0.7819。
- 污染下图级 image AUROC 反而上升（0.5522 → 0.6119），不能作为鲁棒性证据。

本仓结论限定在"冻结特征 + 1-shot + 稠密像素 AUROC"的设定内，涉及 8 个 VisA 类别、单数据集、3 个 seed；官方实现只对照了 PatchCore（图级 ±2 点内），SimpleNet、GLASS 尚未跑。不外推到"任何合成方法都无效"。

## 9. 待补实验与时间线

12-20 判定点之前必须补齐的四项：

1. **类别扩展**：4 类 → 8 类（已完成，见 §3）。
2. **随机种子**：3 个 seed 与配对检验（已完成，n=24，见 §3 与 `docs/C1_SEEDS.md`）。
3. **官方基线**：PatchCore 官方实现已跑（1-shot 0.791 / 全训练集 0.922，见 §3.5 与 `docs/BASELINE_OFFICIAL.md`）；anomalib 版与 WinCLIP 未跑。
4. **显著性**：C1 的 Δ 已给出配对 t 检验；仍需 AUPRO 与逐类置信区间。

下一步（按优先级）：复核 v5line 图级退化的来源（PRO/AUPRO、阈值漂移）；把支持点从 2316 加到 8000 看方差是否收窄；新增 `v5line-shuffle` 对照，判定"配对"是否彻底出局。

时间线：2026-12-08 完成本文 8 个实验 → 12-20 判定论文能否成型 → 12-31 实验冻结 → 2027-01-31 ICMR 2027 截稿（AoE）。

## 10. 许可与引用

MIT，见 [LICENSE](../LICENSE)；引用信息见 [CITATION.cff](../CITATION.cff)。数据集不随仓分发：VisA 见 <https://github.com/amazon-science/spot-diff>。
