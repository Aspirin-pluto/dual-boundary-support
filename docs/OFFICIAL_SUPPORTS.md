# 把支持点接到官方强基座上：没有效果（2026-12-09）

## 一句话

在 SubspaceAD 官方实现（1-shot + 官方增强 ×7，MVTec 15 类）上，把"朝原型收缩的合成支持"按 50% 比例追加进拟合集，
**image AUROC 96.87 → 96.94（+0.07，5/15 类变好）**；等能量噪声对照（jitter）**96.71（−0.15）**。
两个干预都在噪声水平，结论是：**强基座已经饱和，追加任何支持点都推不动它。**

## 设置

| 项 | 值 |
|---|---|
| 仓库 | `third_party/SubspaceAD`（官方），仅打一个本地补丁 `_dbs_augment`（`main.py:197`） |
| 协议 | k=1（每类 1 张正常参考图）、res 448、官方 `--aug_count 7`、PCA 子空间重建打分 |
| 骨干 | `data/tools/dinov2-base`（12 层、768 维），层聚合 `-1,-2,-3,-4`（官方默认 `-12..-18` 对 12 层模型越界） |
| 干预 | `DBS_SUPPORTS=shrink|jitter`，`DBS_SUPPORT_RATIO=0.5`，`DBS_SUPPORT_ALPHA=0.45` |
| 种子 | 官方 42；本表 3 条命令各跑一次（同机同提交） |

命令（数据库 `data/mvtec_ad/mvtech_anomaly_detection`）：

```bash
DBS_SUPPORTS=none   python scripts/repro/run_subspacead.py --data data/mvtec_ad/mvtech_anomaly_detection \
  --model data/tools/dinov2-base --k 1 --res 448 --aug-count 7 "--layers=-1,-2,-3,-4" --tag Lnone
DBS_SUPPORTS=shrink ... --tag Lshrink
DBS_SUPPORTS=jitter ... --tag Ljitter
python scripts/repro/summarize_supp_aug.py     # -> runs/supp_aug/summary.json
```

## 结果（15 类均值，%）

| 臂 | image AUROC | pixel AUROC | AUPRO | 相对 none 的配对差（image） | 变好的类 |
|---|---|---|---|---|---|
| none（官方原样） | **96.87** | **96.81** | **92.89** | — | — |
| shrink（朝原型收缩） | 96.94 | 96.72 | 92.76 | **+0.074** | **5/15** |
| jitter（等能量噪声） | 96.71 | 96.50 | 92.44 | −0.151 | 5/15 |

原始 CSV：`runs/baselines/subspacead_1shot_res448L{none,shrink,jitter}_20261209_17*.csv`
（每组 16 行，含官方 `Average` 行，汇总脚本已剔除）。
证据快照：`runs/supp_aug/summary.json`、`runs/supp_aug/L_*.log`。

## 怎么解释

1. **与"饱和"一致**：官方基座在 15 类上已经 96.9，错误集中在 3 类小缺陷（`macaroni2`、`fryum`、`screw`），
   追加支持点不改变这些类的排序（α=0.45 的收缩量小于类内方差）。
2. **与之前"朝原型收缩有用"不矛盾**：那一结论是在**弱基座**（1 图记忆读出，image 77.7）上得到的，
   增益来自"降低崩溃概率"（ρ = −0.53 ~ −0.82：基座越弱、增益越大）。基座一强，就没有崩溃可救。
3. **对论文的意思**：不能声称"我们的支持点能提升 SOTA"。可写的是**预算/条件论断**——
   在参考图更少、基座更弱（0-shot、跨域、少样本 0 图）时支持点替代记忆库；在 1-shot 强基座上它是零增益。
   这条负结果同时是审稿人最可能问的"那和官方增强比呢"的答案。

## 已知局限

- 只跑了单种子；14 个类的差值在 ±1 内，唯一下降的是 `screw`（−0.9）与 `capsule`（−0.6）。
- 层聚合 `-1..-4` 与 SubspaceAD 论文的默认不同，故本表列在 `docs/ONE_SHOT.md` §7 的"our re-run"语境下，
  不能当作官方数字引用。
- 未测 4-shot 与 672 分辨率。


## VisA aug 0 复核（2026-12-10 03:05）

VisA 的配置在验证协议里改成了 aug 0（见 `docs/VALIDATION_PROTOCOL.md`），所以支持点必须在 aug 0 下再验一次。
同一官方管线、同一骨干（dinov2-base, res 448, layers -1..-8）、VisA 全 12 类、seed 42：

| arm | image AUROC | pixel AUROC | AU-PRO | 配对差（image） | 变好/变差 | 符号检验 p |
|---|---|---|---|---|---|---|
| none（官方原样） | 88.50 | 98.03 | 91.02 | — | — | — |
| shrink（朝原型收缩） | **88.56** | 98.03 | 91.02 | **+0.06** | 5/12 | 0.77 |
| jitter（等能量噪声） | 87.52 | 97.57 | 90.10 | **−0.98** | 1/11 | **0.012** |

结论与 aug 7 那次一致：**收缩式支持点没有效果（+0.06，p=0.77），等能量噪声显著有害（−0.98，p=0.012）**。
两个增强设置 × 两个数据集，四次检验全部同向——支持点在强基座上既无害也无益，噪声则稳定地伤性能。
原始 CSV：`runs/baselines/subspacead_1shot_res448visaA0_supp_{shrink,jitter}_*.csv`；汇总：`runs/supp_visa_a0/summary.json`。

补充协议说明：aug 0 下的 none 行（88.50）与 aug 7 下的 ours 行（87.42）不可直接对比，
前者是"增强关掉"的基座，后者是官方默认；本表只用于回答"支持点是否改变基座"，不用于宣称方法增益。
