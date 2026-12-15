# SubspaceAD 官方代码 · MVTec LOCO 1-shot（2026-12-10）

## 目的
填入 T1 表的 LOCO 两格（image/pixel AUROC），判断是否可作“翻盘”候选。

## 配置
- 数据：`data/tools/datasets/loco_extract/MVTec-LOCO`（HF `jiang-cc/MMAD` 的 LOCO 包，5 类；train/good、validation/good、test/{good,logical_anomalies,structural_anomalies}、ground_truth/<type>/<stem>/000.png）。
- 模型：DINOv2-L/14，分辨率 256；1-shot（每类 1 张 train/good 支持图）、30 视图、PCA ev=0.99、seed 42。
- 官方代码 + 本地补丁（`docs/patches/subspacead_local.patch`）：run_name 截断、`np.trapz`→`np.trapezoid`、`np.quantile` 的 `interpolation`→`method`（numpy 2.x）。

## 结果（seed 42）
| 类别 | Image AUROC | Image AUPR | Pixel AUROC | AU-PRO |
|---|---|---|---|---|
| breakfast_box | 0.6456 | 0.8150 | 0.8288 | 0.6771 |
| juice_bottle | 0.5569 | 0.7874 | 0.8594 | 0.6578 |
| pushpins | 0.5927 | 0.6996 | 0.5177 | 0.4589 |
| screw_bag | 0.6977 | 0.8171 | 0.6450 | 0.5858 |
| splicing_connectors | 0.5216 | 0.6815 | 0.6234 | 0.7142 |
| **Average** | **0.6029** | **0.7601** | **0.6949** | **0.6188** |

CSV：`runs/subspacead_loco_256/.../benchmark_results.csv`

## 判定
- LOCO 的逻辑异常（数量/结构变化）不是局部纹理异常，PCA 重建类方法天然弱；这不是实现 bug，是方法假设与数据集不匹配。
- 与 UniVAD 71.0/75.1、PromptAD 71.2/73.0 相比，SubspaceAD 1-shot 在 LOCO 明显更低。
- 进表方式（2026-12-15 统一）：四格 image AUROC / image AP / pixel AUROC / AU-PRO = 60.3† / 76.0† / 69.5† / 61.9†（CSV 原值 0.6029 / 0.7601 / 0.6949 / 0.6188），脚注 our run + 协议；不用于 Average。
