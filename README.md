# Dual-Sided Boundary Support — 合成支持到底有没有用？

**一句话**：在冻结的 DINOv2 特征上，把"在正常/异常锚点之间合成困难支持"这套机制（审计稿 §5）与"直接使用锚点"做严格等预算对照，**合成系统性地更差，而且骨干越大差得越多**。

本仓是 ICMR 2027 投稿的**可复现证据仓**：正文里的每个数字，都能落到 `docs/runs/` 的一个 JSON、`configs/` 的一份配置、和一次 commit（见 [docs/TABLES.md](docs/TABLES.md)）。

---

## 1. 主结果（C1，1-shot，四臂等预算，每臂 2316 个支持）

| 臂 | 支持怎么来 | ViT-S/14 pixel AUROC | ViT-B/14 pixel AUROC |
|---|---|---|---|
| **v7 direct** | 直接用锚点 | **0.8229** | **0.8714** |
| v5line line | 朝对方类均值移动 | 0.8018 | 0.7739 |
| v5shuffle shuffle | 配对后打乱伙伴 | 0.7490 | 0.6348 |
| v5 paired | 配对锚点之间插值 | 0.7477 | 0.6723 |

- **Δ(v7 − v5)：ViT-S +0.0753 → ViT-B +0.1991**（放大约 2.6×）。
- 同预算下，配对（v5）与假配对（v5shuffle）几乎无差别 → **配对几何本身没有带来信息**。
- 边界版（C1b，支持点放在 f0 的决策边界上）更差：v5star 0.4388，其中 62.6% 的配对因路径不跨界被丢弃。
- 推理期条件化（v6）也差：pixel AUROC 0.6138 vs 纯记忆 0.8000。

图：[fig1_support_geometry.svg](docs/figures/fig1_support_geometry.svg)、[fig2_contamination.svg](docs/figures/fig2_contamination.svg)。

## 2. 全部实验与判决

| ID | 问题 | 关键数字 | 判决 | 证据 |
|---|---|---|---|---|
| C1 | 合成支持 vs 直接锚点（等预算） | v7 0.8229 / v5 0.7477（S）；0.8714 / 0.6723（B） | ❌ 合成更差，容量越大差距越大 | `c1_round1.json` `c1_vitb.json` |
| C1b | 把支持贴到 f0 的决策边界上 | v5star 0.4388；丢弃率 62.6% | ❌ 贴边界也救不回来 | `c1b_round1.json` |
| P1 | 异常侧是否提供正常侧没有的信息 | abn_heavy 0.9018 vs both 0.8569 vs norm_heavy 0.6973 | ⚠️ 混入信息量，未分离 | `p1_round1.json` |
| P1b | 异常侧增益是否只是"重复采样" | abn_dup400 0.9173 ≥ abn_heavy 0.9018 | ❌ 覆盖度假设被证伪 | `p1_dup_control.json` |
| P2 | 学到的 f 是否在边界带优于记忆读出 | band AUROC：memory 0.5497 vs f 0.5096；融合在总面积上反超（0.8499 vs 0.7980） | ⚠️ 优点只在平坦区域，不在边界 | `p2_metric.json` |
| C2 | 假异常锚点污染到什么程度致命 | c0 0.8381 → c25 0.7713 → c50 0.7819；image AUROC 反向上升 0.5522→0.6119 | ⚠️ 缓慢单调损伤 + 图级指标会骗人 | `c2_contam.json` |
| v6 | 推理期冻结支持条件化 | 0.6138 vs memory 0.8000；cashew 98% start_crossed | ❌ 跨域后 f0 的"正常"定义失效 | `v6.json` |
| 基座 | 1-shot 记忆读出 | image AUROC 均值 0.8015，pixel 0.9298 | ✅ 基线可用 | `fewshot_k1_shotonly.json` |
| 探针 | 配对歧义 → 边界不确定性 | 控制面积后 ρ ≈ −0.03；面积与误差 |ρ|≈0.77 | ❌ 已证伪 | `p1_probe2.json` |

## 3. 三条命令

```bash
# 1) 环境（conda, python 3.11）
conda env create -f environment.yml && conda activate dbnd
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

# 2) 自测（不需要 GPU、不需要数据）
python tests/test_metrics.py && python tests/test_anchor.py

# 3) 复算论文里的每一张表与两张图
python scripts/repro/make_tables.py && python scripts/repro/make_figures.py
```

跑主实验（需要 VisA 与 GPU，约 40 min/骨干）：

```bash
python scripts/make_index.py --dataset visa --root D:/data --out data/index/visa_1cls.json
python scripts/repro/run_c1.py    --model vit_small_patch14_dinov2.lvd142m --out runs/c1/c1_round1.json
python scripts/repro/run_c1.py    --model vit_base_patch14_dinov2.lvd142m  --out runs/c1_vitb/c1_vitb.json
python scripts/repro/make_tables.py
```

## 4. 目录

```
src/                指标、冻结骨干、记忆读出、锚点/配对/局部几何、预测器
scripts/
  make_index.py     数据集 → 统一索引（唯一需要数据的入口）
  repro/            论文数字的生产线：run_c1/c1b/p1/p2/c2/v6 + make_tables + make_figures
  dev/              诊断与冒烟（diag_scores、smoke_encoder、_runtests），不产生论文数字
configs/            一个实验一份配置（从 runs 的 args 固化而来）
tests/              纯 assert 的测试，pytest 与 `python tests/*.py` 都能跑
docs/               TABLES.md（生成）、results.csv（生成）、各实验记录、runs/ 证据快照
runs/               运行输出，不入库
```

## 5. 数字怎么追溯（本仓的硬约定）

1. 每个实验 = 一个 config（`configs/<id>.json`）= 一次 commit；
2. 运行输出落在 `runs/`（不入库），但**冻结的证据快照在 `docs/runs/`（入库，80 KB）**；
3. `docs/TABLES.md` 与 `docs/results.csv` 由 `scripts/repro/make_tables.py` 生成，带生成时间、commit、以及每个源 JSON 的 sha256；
4. CI 跑 `make_tables.py --check`：表与证据不一致就红，防止手改数字。

## 6. 已知负结果（保留，不删）

- "配对歧义 → 边界不确定性"已证伪：控制缺陷面积后 ρ ≈ −0.03。
- "合成的支持优于直接锚点"已证伪：三次独立实现（v5 / C1b / v6）、两个骨干同向。
- "可靠性筛选能去掉污染"已证伪：c25filt 0.7618 < c25 0.7713，c50filt 0.7671 < c50 0.7819。
- 图级 image AUROC 在污染下反而上升（0.5522 → 0.6119），**不能**用作鲁棒性证据。

## 7. 明确限制

4 个 VisA 类别、单数据集、单 seed；尚未跑官方实现（anomalib PatchCore / SimpleNet / GLASS / PGBl）作为外部对照；结论限定在"冻结特征 + 1-shot + 稠密像素 AUROC"的设定内，不外推到"任何合成都不行"。

## 8. 时间线

- 2026-12-08：主实验与机制验证完成（本仓的 8 个实验）
- 2026-12-20：论文成型判定点（8 类 × 3 seed + 官方基线 + P1 干净对照）
- 2026-12-31：实验冻结
- 2027-01-31：ICMR 2027 截稿（AoE）

## 9. 许可与引用

MIT，见 [LICENSE](LICENSE)；引用信息见 [CITATION.cff](CITATION.cff)。数据集不随仓分发：VisA 见 <https://github.com/amazon-science/spot-diff>。
