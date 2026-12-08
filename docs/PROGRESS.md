# 进度板（每次 checkpoint 更新，写在 repo 里，不依赖界面）

**规则**：这份文件是"任务进度"的唯一权威来源。本地时间 + 产物 + 一句证据。
用户随时可在 GitHub 上打开它，或在命令行 `type docs\PROGRESS.md`。

---

## 当前轮次：C1 四臂（判定点 2026-12-20）

| 检查点 | 截止 | 状态 | 产物 / 证据 |
|---|---|---|---|
| CP0 基础链路 | 12-07 | ✅ 完成 | `src/metrics.py`（23 测试）、`src/score.py`、1-shot 基座 mean image AUROC **0.801** |
| CP1 锚点与配对 | 12-08 17:30 | ✅ 完成（17:55） | `src/anchor.py` + `tests/test_anchor.py` **14/14 通过**；commit `b52ce84` 已推送 |
| CP2 预测器 + 四臂冒烟 | 12-08 19:00 | ✅ 完成 | `src/predictor.py`、`scripts/repro/run_c1.py`（1-shot + 特征缓存）；冒烟通过 |
| CP3 C1 第一张表 | 12-08 21:30 | ✅ 完成 | `docs/C1_ROUND1.md`：v7 0.823/0.695 > v5line > v5shuffle ≈ v5 0.748/0.624（commit `c2f6a97`） |
| CP4 C1b 贴边界 | 12-08 | ✅ 完成 | `docs/C1B.md`：v5star 0.409/0.556 远差于 v7 0.798/0.641，62.6% 对被丢弃（commit `4c88f75`） |
| CP5 难度配比 + 指标复核 | 12-08 | ✅ 完成 | `docs/P1.md`（abn_heavy 0.902/0.727 最优，但等于用更多异常信息）、`docs/P2.md`（memory 在 AP/band 上碾压 f） |
| CP6 C2 污染剂量-反应 | 12-08 | ✅ 完成 | `docs/C2.md`：50% 污染仅掉 0.056，筛子无效且有害，image AUROC 随训练分布漂移（commit `005c02d`） |
| CP7 v6 推理期条件化 | 12-08 | ✅ 完成（**负**） | `docs/v6.md`：pixAUC 0.614 vs memory 0.800；cashew 98% 对 start_crossed（`runs/v6/v6.json`） |
| CP8 ViT-B/14 复跑 C1 | 12-08 | ✅ 完成（**负，且更负**） | `docs/VITB.md`：v7 0.871 vs v5 0.672，差距从 0.075 放大到 0.199（`runs/c1_vitb/c1_vitb.json`） |
| CP9 仓库工程化（投稿级） | 12-08 22:50 | ✅ 完成 | 数字可追溯链：`docs/runs/` 证据快照 + `docs/TABLES.md`/`results.csv`（脚本生成，CI `--check`）+ `configs/*.json` 10 份 + LICENSE/CITATION/CI/Makefile；`scripts/` 分 `repro/` 与 `dev/` |

## 已完成的关键结论（避免重复踩坑）

1. **零参考跨类别不可行**：源 pcb1-4 → 目标类，图级 AUROC 0.31–0.58（低于随机），像素 0.68–0.93。
   - 加多样性源池后像素升、图级更差（0.31/0.39/0.44）→ 判死刑，不再投入。
   - 产物：`runs/xtab/cross_category_*.json`（不入库，结论已写回本文件与 README）。
2. **1-shot 基座成立**：K=1 时图级 0.67–0.89（均值 0.801），像素 0.80–0.996。
   - 产物：`runs/base/fewshot_k1_shotonly.json`。
   - macaroni1 为弱类（0.671），主表须单列。
3. **"配对歧义 → 边界不确定性"已证伪**（控制缺陷尺寸后 ρ ≈ -0.03），只能作为设计动机，不能作为主张。
4. **导师稿机制六种形态全部为负**：训练期合成（v5）、直接锚点（v7 最强）、贴边界（C1b）、难度配比（P1）、污染鲁棒（C2）、冻结推理期条件化（v6）。共同点：**合成/条件化从未赢过"直接用记忆分数"**。
5. **指标陷阱**：image AUROC 随训练分布漂移（C2 污染后反而升高）；pixel AP 与 image AUROC 可以完全相反（P2）。主判据用 pixel AP + band AP + 干净图误报率，image AUROC 只作参考。
6. **可靠性筛子/难度优先选样一致有害**（C2、P1b）：筛掉的是信息量最大的难负样本。

## 设定（已定）

- 主设定 **1-shot**（每目标类 1 张正常图，取 train split）。
- 零参考作为负结果写进论文（附实测数字），不作为卖点。
- 冻结协议：f 只在源域 pcb1-4 上训练；目标域只用 K 张正常图建参照，**不更新参数**。

## 下一步（按序）

1. **12-09：A/B 路定案**（ViT-B 已否掉最后一个外因解释，机制判决生效）。
   - A 路：审计式论文——六形态负结果 + 指标陷阱 + 协议；需补 anomalib 官方基线 `[A1][A2]`。
   - B 路：换问题为"证据加权/校准"（异常侧证据值钱 + image AUROC 不可信两条线索）。
2. 12-10~14：官方基线（anomalib PatchCore / WinCLIP）跑通并记录；协议冻结文档。
3. 12-15~20：主实验补齐 → 12-20 判定论文是否成型。

## 未推送

从 `5f09da6` 之后的所有提交（C1 表、C1b、P1/P1b、C2、v6、ViT-B、本次工程化）都在本地——需用户在本机执行
`git push origin main`（沙箱里 git 起不了凭据助手，推送只能由本机完成）。

