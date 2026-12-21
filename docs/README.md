# 早期实验与论文表格

[项目主页](../README.md) · [T1 主对比表](tables/T1_big_table.md) · [阶段报告 PDF](report_stage2.pdf) · [双侧边界研究](boundary-study.md) · [单参考实验索引](../research/README.md)

本目录按历史阶段保留。下表的自动生成入口覆盖早期边界实验。T1 的复跑来源和后续检测器结果在独立索引中列出。

| 文件 | 内容 | 生成方式 |
|---|---|---|
| [TABLES.md](TABLES.md) | 早期边界实验表（每个实验一节，含关键对比 Δ） | `scripts/repro/make_tables.py` 生成，勿手改 |
| [results.csv](results.csv) | 长表：experiment / variant / target / metric / value | 同上 |
| [runs/](runs/) | 证据快照（80 KB）：表格的原始 JSON，随仓分发以便复算 | 手工冻结 |
| [figures/](figures/) | fig1（C1 四臂 × 两骨干）、fig2（C2 剂量-反应） | `scripts/repro/make_figures.py` |
| [PROGRESS.md](PROGRESS.md) | 实验日志：阶段、产物与下一步 | 人工更新 |
| [DECISIONS.md](DECISIONS.md) | 方向级决策与理由（含被否掉的路） | 人工更新 |
| [EXPERIMENTS.md](EXPERIMENTS.md) | 实验清单与协议约定 | 人工更新 |
| [C1_ROUND1.md](C1_ROUND1.md) | C1 第一轮（四臂，ViT-S） | 人工 |
| [VITB.md](VITB.md) | C1 的骨干对照（ViT-B） | 人工 |
| [C1B.md](C1B.md) | C1b：支持点贴到 $f_0$ 决策边界 | 人工 |
| [P1.md](P1.md) / [P2.md](P2.md) | 单侧与双侧信息、边界带与融合读出 | 人工 |
| [C2.md](C2.md) | 假异常污染剂量-反应 | 人工 |
| [v6.md](v6.md) | 推理期冻结支持条件化 | 人工 |
| [WEEKLY.md](WEEKLY.md) | 周报 | 人工 |

约定：`TABLES.md`、`results.csv`、`figures/` 一律由脚本生成；提交前运行 `make check`，CI 同步校验。
