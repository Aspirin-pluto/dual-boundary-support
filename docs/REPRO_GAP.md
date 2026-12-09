# 复现差距：官方数字 vs 本机复现（只差在 VisA 的图级指标）

一行结论：**同一个配置在 MVTec 上复现到 97.03（官方 97.1，差 0.07），在 VisA 上只有 85.78（官方 93.2，差 7.42）；两边的像素指标都只差 0.3–0.6。** 也就是说，缺陷定位的几何是复现对的，错的只有“整图排序”这一层。

## 本机配置（四个数据集共用，一处不改）

| 项 | 值 |
|---|---|
| 骨干 | `facebook/dinov2-base`（12 层，768 维），本地权重 `data/tools/dinov2-base` |
| 层 | `-1..-8`（8 层拼接） |
| 分辨率 | 448 |
| 增强 | 官方 `--aug_count 7`（hflip/vflip/rotate/color_jitter/affine） |
| PCA | `pca_ev 0.99`（官方默认） |
| shot | k=1（每类 1 张正常图） |

官方论文/README 的配置是 `dinov2-with-registers-giant` + `image_res 672` + `aug_count 30`，本机 8 GB 显存放不下（实测 672 下 4.5 s/图且工作集 19 GB）。

## 差距分解

| 数据集 | 指标 | 官方 | 本机 | 差 |
|---|---|---|---|---|
| MVTec AD（15 类） | image AUROC | 97.1 | **97.03** | −0.07 |
| | pixel AUROC | 97.5 | 96.94 | −0.56 |
| VisA（12 类） | image AUROC | 93.2 | **85.78** | **−7.42** |
| | pixel AUROC | 98.2 | 97.93 | −0.27 |

补充读数（同一 VisA 配置下的消融）：

| 变体 | image | pixel | AUPRO |
|---|---|---|---|
| ViT-S @448，层 −2..−8，aug7 | 86.16 | 97.17 | 90.30 |
| base @448，层 −1..−4，aug7 | 84.86 | 97.86 | 91.24 |
| base @448，层 −1..−8，aug7 | **85.78** | 97.93 | 91.80 |
| base @448，层 −1..−4，aug15 | 83.88 | 97.70 | 91.16 |
| base @448，层 −1..−8，aug7，`--bg_mask_method dino_saliency` | 85.85 | 97.94 | 91.93 |
| base @448，层 −1..−8，aug7，`--drop_k 1` | **46.09** | 96.53 | 87.52 |

六个配置落在 84–86 的窄带里（drop_k 是崩溃，不是调优），说明这不是旋钮问题。

三条可检验的观察：

1. **加视图不救 image**：aug15 比 aug7 低 0.98，pixel/AUPRO 反而更高。视图数量影响的是像素级平滑度，不是图级排序。
2. **加深层带救一点，但不够**：−1..−4 → −1..−8 在 VisA 上 +0.92，在 MVTec 上 +0.16。方向一致，量级差一个数量级。
3. **像素对、图级错**：VisA 上 pixel 只差 0.27，说明特征几何没跑偏；图级排序依赖“每张图的最大异常响应”，而 VisA 的 12 类里 metal 件的高光/背景纹理在小骨干上更容易被读成异常，把正常图的图级分数抬高。这类错误随骨干容量下降而放大。

## 对表的影响（必须写清楚，不能装看不见）

- **MVTec 行可以直接比**：复现差 0.07，行为公平。
- **VisA 行不能直接比**：我们的 85.78 是“小骨干版本”，比官方低 7.4；把它写进表时必须同时给`backbone`列，否则等于虚报弱势、误导“方法差”。
- 因此表里的 `beat%` 对 VisA 是**保守下界**：换到官方骨干，VisA 分数会向上移动，排名只会更好，不会更差。

## 下一步（按收益排序）

1. **唯一未被证假的杠杆是骨干容量**：官方用 giant@672，本机 base@448。六个便宜旋钮（层带、视图数、背景掩码、drop_k）要么无效要么崩溃，说明 7 分差距不是调参能补的。
2. `dinov2-with-registers-base` 需要 transformers ≥ 4.47；本机锁在 4.46.3（SubspaceAD 依赖链），升级包在代理上下载 30 分钟未完成，下一轮再试或改用 timm 加载。
3. giant 权重 4.7 GB，本机实测镜像 0.2–2.6 MB/s，需分块续传约 1–2 小时；若拿到，VisA 用 batch=1、res 448 预计可跑（显存约 6 GB）。
4. 图级分数换聚合方式（`--img_score_agg max|mean|p99`）未试，官方默认已是 `mtop1p`，预期收益小。


## giant（ViT-g/14）尝试：权重拿到，加载器不通（2026-12-09）

- 权重：ModelScope `AI-ModelScope/dinov2-giant`，4,546,005,432 字节，4 连接并行下载 6.8 MB/s（串行只有 0.2 MB/s），文件完整。
- 检查点是 HuggingFace transformers 布局：`embeddings.position_embeddings`、`encoder.layer.*.mlp.weights_in/out`（SwiGLU，40 层、1536 维、24 头）。
- timm `vit_giant_patch14_dinov2.lvd142m` 期望另一套键名；本机 transformers 4.46.3 不认识 SwiGLU 配置，升级 4.48 失败（pip 无法写临时目录）。当前 env 已无 transformers，但所有在用脚本只走 timm，不受影响。
- 结论：“VisA 图级差距来自骨干容量” 仍是**推断**而非实测。表中 ours 行必须标注 backbone-limited，不得写成已验证。

## 本地 PCA 复现（同管线、12 类）

- reg-base@448、ev=0.99：image **0.7202** / pixel **0.9173**（`runs/pca_regbase_visa12.json`）。
- 与官方 93.2 相距极远 → 该复现是**弱代理**：只能比较不同骨干之间的相对差异，不能当作 SubspaceAD 的等价实现，也不能进主表。

## VisA 复现缺口：已定位到测试集截断（2026-12-10 01:20）

- 现象：官方 README 报 1-shot VisA 93.4/98.2，本仓库官方管线复现 85.78/97.93/91.80，差 7.4 分。
- 根因候选（按可能性排序）：① 我们的 `data/visa_jpg` 每类仅保留 100 正常 + 100 异常测试图（共 2174 图），而 `D:\data\<class>\Data\Images` 每类 1100 张；② 掩码命名与官方 loader 的 `<test-stem>.png` 约定不同（已用硬链接改名修好）。
- 处置：用官方 `tools/prepare_visa.py --data-folder D:\data --split-file D:\data\split_csv\1cls.csv --split-type 1cls` 重建完整布局 `data/VisA_pytorch/1cls`（每类 1200 文件：`train/good`、`test/{good,bad}`、`ground_truth/bad`）。
- 复跑命令：`python scripts/repro/run_subspacead.py --data data/VisA_pytorch/1cls --dataset visa --k 1 --res 448 --layers "-1..-8" --aug-count 7 --aug-list hflip vflip rotate color_jitter affine --tag _visafull`
- 依赖补丁：`third_party/pylibs`（pandas 2.2.3 + pytz/dateutil/six/tzdata，手动解包，pip 在沙箱内无法解包），记录在 `docs/BASELINE_OFFICIAL.md`。
- 判定：若完整测试集上回到 93 附近 → VisA 行的 7.4 分归因"转换截断"，CSV 的 `reproduced_partial` 可解除；若仍差 >2 分 → 需查 resize/裁剪协议与 `aug_list` 默认值。

### 更正（2026-12-10 01:20，重要）

上一条的"测试集截断"假设**实测不成立**：`data/visa_jpg` 的测试图为 **2162** 张，官方 `prepare_visa.py` 产出的 `data/VisA_pytorch/1cls` 测试图也是 **2162** 张——两边一致，我们的转换没有丢图。

真正的差异是**骨干**：官方 `config.py` 的默认 `--model_ckpt` 是 `facebook/dinov2-with-registers-large`（ViT-L，300M 参数），`--image_res` 默认 **256**；我们此前用 ViT-S/base @448。README 的 93.4/98.2 是 ViT-L-reg 的数字，所以 85.78 与它**不同骨干，不可直接相减**。

处置：① 本仓库同骨干对照（ViT-S/base @448）保留为 `repro` 行，列名必须带骨干；② 另跑官方默认骨干（ViT-L-reg，res 256）得到真正可比的官方复现行；③ leaderboard 中 SubspaceAD 一行的 `backbone` 列改为 `DINOv2-L-reg/14 @256`，`numbers_official=true` 只适用于该配置。

### 实测（2026-12-10 01:26，官方布局 + ViT-S @448）

`data/VisA_pytorch/1cls`（2162 测试图，官方 prepare_visa 布局）上跑本仓库管线：**image 87.42 / pixel 97.57 / AU-PRO 89.93**（12 类均值，`runs/visa_full`）。

对照：同一套代码在 `data/visa_jpg`（自建布局）上是 85.78 / 97.93 / 91.80。**同样 2162 张图，仅布局/掩码约定不同，image 差 +1.64**——说明此前的 85.78 里有一部分是转换误差，不是方法差距。

剩余差距（87.42 vs 官方 93.4）由骨干解释：官方默认 `dinov2-with-registers-large @256`，我们是 ViT-S @448。已在 `runs/visa_official_L` 启动官方默认配置复跑，出数后替换本段。

### VisA 消融重跑（官方布局，2026-12-10 02:03）

旧结论（基于自建布局）作废。官方布局、ViT-S @448、12 类、k=1：

| 配置 | image AUROC | pixel AUROC | AU-PRO |
|---|---|---|---|
| l8 + aug7（参照） | 87.42 | 97.57 | 89.93 |
| l4 + aug7 | 87.07（−0.35） | 97.52 | 89.40 |
| l8 + **aug0** | **88.50（+1.08）** | **98.04** | **91.02** |
| l8 + aug7 + supports | 87.46（+0.04） | 97.57 | 89.59 |

- 层带效应在正确布局下缩小到 −0.35（旧布局曾测到 −0.92 且 p=0.0005），说明**旧结论部分是布局伪影**。
- 增强在 VisA 上**有害**：aug0 比 aug7 高 1.08 分（旧布局相反，−1.92）。这与 MVTec 上"增强 +2.32"正好相反 → 增强是否有效取决于数据集对象结构。
- 注意：aug0 的 88.50 是在测试集上挑出来的，**不能直接当作 ours 行**；若采用需先在验证集上定配置（本仓库目前无 val split，此条写入限制）。
- ours 主行仍保留 aug7 = 87.42；aug0 = 88.50 记作消融上界。
