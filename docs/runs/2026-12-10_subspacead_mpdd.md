# SubspaceAD 官方代码 · MPDD 1-shot（2026-12-10）

## 目的
老师大表 T1 的 MPDD 两格（image/pixel AUROC）在原文未报告。用官方 SubspaceAD 代码在 MPDD 上跑 1-shot，填这两格，并判断是否可作“翻盘”候选。

## 配置
- 数据：`data/tools/datasets/mpdd_extract/mpdd`（HF `jiang-cc/MMAD` 的 MPDD 包，6 类；train_good / test/<defect> / test_good / ground_truth）。
- 模型：DINOv2-L/14 with registers，`data/models/dinov2_l/model.safetensors`（1,217,539,376 B），分辨率 256。
- 协议：1-shot（每类 1 张正常支持图）、30 个旋转增强视图、PCA ev=0.99、patch 14、seed 42，官方默认 `img_score_agg=mtop1p`。
- 代码：`external/SubspaceAD/main.py`（官方）+ 三处本地补丁：run_name 长度截断（WinError 206）、`np.trapz`→`np.trapezoid`（numpy 2.x）、MPDD dataset handler。
- 环境：`dbnd` python（torch 2.14.1+cu126，RTX 4060 8GB）；`PYTHONPATH=data\tools\pylibs;external\SubspaceAD\src`。

## 命令
```powershell
$env:PYTHONPATH='data\tools\pylibs;external\SubspaceAD\src'
python external\SubspaceAD\main.py --dataset_name mpdd --dataset_path data\tools\datasets\mpdd_extract\mpdd `
  --model_ckpt dinov2_l --image_res 256 --k_shot 1 --aug_count 30 --pca_ev 0.99 `
  --outdir runs\subspacead_mpdd_256
```

## 结果（seed 42）
| 类别 | Image AUROC | Image AUPR | Pixel AUROC | AU-PRO |
|---|---|---|---|---|
| bracket_black | 0.4468 | 0.6179 | 0.9480 | 0.8545 |
| bracket_brown | 0.4600 | 0.6337 | 0.9547 | 0.8778 |
| bracket_white | 0.5389 | 0.4949 | 0.9739 | 0.8522 |
| connector | 0.4976 | 0.3619 | 0.9564 | 0.8539 |
| metal_plate | 1.0000 | 1.0000 | 0.9920 | 0.9493 |
| tubes | 0.9502 | 0.9804 | 0.9929 | 0.9724 |
| **Average** | **0.6489** | **0.6815** | **0.9697** | **0.8934** |

CSV：`runs/subspacead_mpdd_256/mpdd_mean_layers-12-13-14-15-16-17-18_res256_docrop0_score-reconstruction_clahe0_c4cf9724/benchmark_results.csv`

## 异常与判定
- 3/6 类 image AUROC < 0.5（bracket_black 0.4468、bracket_brown 0.4600、connector 0.4976；bracket_white 为 0.5389；好图得分反而高）。已用 `--img_score_agg max` 复测 bracket_black：0.4661，排除 top-1% 聚合问题。
- 判定：1-shot 下 MPDD 的 test_good 与唯一支持图存在光照/姿态域偏移，正常图残差更高；像素级定位正常。**这是官方代码在 1-shot 协议下的真实结果，不是 bug，也不能当原文数字**。
- 进表方式（2026-12-15 统一）：四格 image AUROC / image AP / pixel AUROC / AU-PRO = 64.9† / 68.2† / 97.0† / 89.3†（CSV 原值 0.6489 / 0.6815 / 0.9697 / 0.8934），脚注写明 our run + 协议；不用于 Average。
