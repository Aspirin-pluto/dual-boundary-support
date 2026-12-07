# Dual-Sided Boundary Support · 零参考异常定位

> 一句话：**在"目标类没有任何参考图"的条件下，验证双侧边界支持合成是否、以及在什么污染程度内，能改善冻结检测器的像素级异常定位。**

- 目标会议：**ACM ICMR 2027**（截稿 2027-01-31 23:59 AoE，双盲）
- 实验冻结：**2026-12-31**｜论文成型判定：**2026-12-20**
- 方向锚点：导师提供的 *Dual-Sided Boundary Support Synthesis: A Reference and Novelty Audit*（不随仓库分发）

---

## 1. 要回答的三个问题

| 编号 | 问题 | 判定实验 |
|---|---|---|
| **P1** | 双侧证据是否提供**不同**信息（单侧是否就够） | 单侧 vs 双侧（等预算） |
| **P2** | **合成支持**是否优于**直接条件化**；**成对**是否优于独立双侧 | v7 / v5 / v5-line / v5-shuffle 四臂 |
| **P3** | 锚点被污染到什么程度，增益会**反转**为损害 | 源域注入 0/10/25/50% 假异常锚点 |

**主判据**：共同"模糊像素"子集上的 pixel AP 差 ≥ 1.5 点，且**干净图像误报不上升**。

---

## 2. 当前状态

| 模块 | 状态 |
|---|---|
| 环境（conda `dbnd` + torch cu126 + RTX 4060） | ✅ |
| 数据（VisA 12 类，官方 1cls 划分已解析） | ✅ |
| 指标库（AUROC / AP / PRO-AUPRO / 边界带 / 区间覆盖率，含自测） | ✅ |
| 特征链路（冻结 DINOv2 ViT-S/14 @448，16.6 ms/图） | ✅ |
| 严格零参考协议（源/目标类别隔离） | ⬜ 进行中 |
| 官方基线（anomalib PatchCore） | ⬜ 未开始 |
| 四臂主实验（P2） | ⬜ 未开始 |
| 污染剂量-反应（P3） | ⬜ 未开始 |

---

## 3. 目录

```
src/
  metrics.py     像素级指标（AUROC/AP/PRO-AUPRO/边界带/区间覆盖率）
  score.py       冻结特征评分（距离记忆 / 局部平滑 / 上采样）
  index.py       数据集 → 统一索引
  split.py       按官方 split CSV 重建 train/test
  contracts.py   各实验阶段必须实现的函数契约
scripts/         命令行入口（建索引、跑基线、特征冒烟测试）
experiments/     探针与消融（含已证伪实验，保留原始记录）
configs/         实验矩阵（v0–v7），一个变体一份配置
tests/           无依赖自测（python tests/test_metrics.py）
docs/            实验记录 / 周报 / 决策记录
runs/            运行输出（不入库）
third_party/     官方实现（不入库）
```

---

## 4. 怎么跑

```bash
# 1) 环境
conda create -n dbnd python=3.11 -y && conda activate dbnd
pip install -r requirements.txt

# 2) 自测（不需要 GPU）
python tests/test_metrics.py

# 3) 建索引（VisA 需按官网下载，放到 D:\data）
python scripts/make_index.py --dataset visa --root D:/data --out data/index/visa.json
```

---

## 5. 数据

VisA（Visual Anomaly，CC BY 4.0）不随仓库分发；请从
<https://github.com/amazon-science/spot-diff> 获取。MVTec AD（CC BY-NC-SA 4.0）需官网申请。

---

## 6. 复现约定

1. 一个实验 = 一个 commit = 一个 `configs/*.json`；
2. 每次运行在 `runs/<date>/<variant>/` 落盘 `config.json`、`metrics.csv`、`commit.txt`；
3. 阈值 / κ / λ 只在**源域 dev**上选，目标集只评一次；
4. 负结果同样记录在 `docs/EXPERIMENTS.md`。

---

## 7. 已知结论（含负结果）

- ❌ **"配对歧义 → 边界不确定性"已证伪**：控制缺陷尺寸后 Spearman ρ ≈ −0.03（见 `experiments/p1_probe2.py`）。
- ⚠️ 边界类指标与缺陷面积强相关（|ρ| ≈ 0.77），所有边界指标必须按尺寸分层报告。
