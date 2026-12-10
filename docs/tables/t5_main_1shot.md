# 1-shot 工业异常检测主表（靶子）v2 · 已核实

> 协议：**K=1（每类 1 张正常参考图）**；指标 image-level AUROC / pixel-level AUROC。
> 来源规则：只认一手来源（camera-ready / 论文表 / 官方 repo）；第三方复现不顶替官方值，转引必标注。
> 结论先行：**SubspaceAD (CVPR'26) 是当前 1-shot 顶点 98.0/97.6（MVTec）、93.3/98.3（VisA）；我们当前 97.0/96.9、88.5/98.0 仍在其下，且骨干不同不可直接比。**

## 主表（baselines，全部 1-shot）

| 方法 | Venue | Backbone | MVTec I | MVTec P | VisA I | VisA P | BTAD I/P | MPDD I/P | Real-IAD |
|---|---|---|---|---|---|---|---|---|---|
| PFSRN | IEEE TASE 2026 | 未公开 | 97.8 | NF | 96.0 | NF | NR | 88.3 / NF | NR |
| SubspaceAD | CVPR 2026 | DINOv2-G @672 | **98.0** | **97.6** | **93.3** | **98.3** | NR | NR | NR |
| UniVAD | CVPR 2025 | SAM+RAM+CLIP | 97.8 | 96.5 | 93.5 | 98.2 | NR | NR | NR |
| AnomalyDINO | WACV 2025 | DINOv2-S @672 | 96.6 | 96.8† | 87.4 | 97.8 | NR | NR | NR |
| PromptAD | CVPR 2024 | VV-CLIP | 94.6 | 95.9 | 86.9 | 96.7 | NR | NR | NR |

**NF** = 一手来源未找到（PFSRN pixel 在 IEEE 付费墙后）；**NR** = 该文未报该数据集；**†** = 转引自 SubspaceAD Table 1。

## 我们的位置（Ours，当前）

| 变体 | 骨干/分辨率 | MVTec I | MVTec P | VisA I | VisA P | BTAD I |
|---|---|---|---|---|---|---|
| Ours（无 supports，复现管线） | ViT-S @448, l8, 7 views | 97.0 | 96.9 | 88.5 | 98.0 | 92.4 |
| Ours（+ paired supports） | ViT-S @448, l8, 7 views | 97.0 | 97.6 | 87.5 | 97.6 | — |

## 关键判定（先看这三条）

1. **顶点 = SubspaceAD 98.0/97.6、93.3/98.3**。第二梯队 UniVAD 97.8/96.5、PFSRN 97.8（仅 image）、AnomalyDINO 96.6/96.8；PromptAD 94.6/95.9 最低。
2. **我们没 beat 顶部**：+supports 后 97.0/97.6（MVTec）、87.5/97.6（VisA），仍低于 SubspaceAD，且 VisA image 低于 UniVAD/PFSRN。
3. **但当前数不可直接比**：我们 = **ViT-S @448 / 7 views**，SubspaceAD = **DINOv2-G @672 / 30 views**。差 1.0–1.5 点很可能来自骨干/分辨率。公平对照**只需补一次**：官方 DINOv2-G @672 管线跑我们的 supports（A4 可比性要求，非防御实验）。

## 逐条来源（A4）

- **SubspaceAD**（CVPR 2026，[repo](https://github.com/CLendering/SubspaceAD)）：camera-ready 摘要/Table 1 = 98.0/97.6（MVTec）、93.3/98.3（VisA）— [CVF 摘要页](https://openaccess.thecvf.com/content/CVPR2026/html/Lendering_SubspaceAD_Training-Free_Few-Shot_Anomaly_Detection_via_Subspace_Modeling_CVPR_2026_paper.html)。**注意内部不一致**：该文正文 §实验 仍写 97.1/97.5；arXiv v3（2026-05-13）摘要 = 97.1/97.5、93.2/98.2 — [arXiv:2602.23013](https://arxiv.org/abs/2602.23013)。主表取 camera-ready Table 1（98.0/97.6）。
- **UniVAD**（CVPR 2025，1N，[repo](https://github.com/FantasticGNU/UniVAD)）：Table 1 image "MVTec 97.8, VisA 93.5, LOCO 71.0"；pixel "MVTec 96.5, VisA 98.2, LOCO 75.1" — [arXiv:2412.03342](https://arxiv.org/abs/2412.03342)（ar5iv Table 1）。
- **AnomalyDINO**（WACV 2025，[repo](https://github.com/dammsi/AnomalyDINO)）：MVTec image 96.6 — [arXiv:2405.14529](https://arxiv.org/abs/2405.14529) 摘要（"93.1→96.6"）；VisA 87.4/97.8 @672 — 论文 Table 3（经译文中转）+ SubspaceAD Table 1 双源一致；MVTec pixel 96.8 转引自 SubspaceAD Table 1（†）。
- **PromptAD**（CVPR 2024，pp.16838–16848，[repo](https://github.com/FuNz-0/PromptAD)）：Table 1（多 seed）1-shot 94.6±1.7 / 95.9（MVTec）、86.9±2.3 / 96.7（VisA）— [arXiv:2404.05231](https://arxiv.org/abs/2404.05231)。**96.6 是 4-shot，不是 1-shot。**
- **PFSRN**（IEEE TASE 2026-03，DOI 10.1109/11419155，无 arXiv/repo）：摘要 image "97.8 / 96.0 / 88.3 on MVTec-AD/VisA/MPDD" — [IEEE 页](https://ieeexplore.ieee.org/document/11419155)（付费墙）。pixel **NOT FOUND**；不补猜值。

## 公平对照行（DINOv2-G @672）：受阻，需决策（2026-12-10）

- 目标：用官方 SubspaceAD 设置（DINOv2-G @672、30 aug views）跑一次 Ours，得到与对手同骨干的可比行。
- 现状：
  - 本地 `data/tools/giant_ms.safetensors`（4335MB）是 **HF `Dinov2Model`** 格式，`use_swiglu_ffn=true` + `layerscale_value=1.0`（SwiGLU FFN + LayerScale）→ timm 的 `vit_giant_patch14_dinov2` 无法映射（键名/MLP 结构都不同）。`runs/giant/mvtec.log`（12-09）即在此失败。
  - 已修 timm 格式的 pos-embed 前缀插值（保留 CLS/register 前缀），但 HF SwiGLU 权重仍不可用。
  - 官方 SubspaceAD 代码走 transformers（`third_party/pylibs` 4.46.3）：plain `dinov2` 可加载，但 4060 8GB 上 G@672 fp32 大概率 OOM；`dinov2-reg-large` 已因 `dinov2_with_registers` 不被识别而失败。
- 路径（二选一）：
  1. 下 timm 格式 G 权重（`timm/vit_giant_patch14_dinov2.lvd142m`，约 4.3GB，HF 镜像）→ 走我们自己的 timm 管线；先测 fp16 显存（当前 8GB）。
  2. 租一次 GPU（≥24GB）→ 官方 repo + 官方 G 权重跑 Ours supports，最稳可复现。
- 在路径选定前，主表 Ours 行保留 ViT-S @448 并标注；**不猜 G 行数字**。

## 待补（不阻塞主表）

1. PFSRN pixel AUROC（付费墙；找作者版/预印本）。
2. BTAD / Real-IAD：5 个 baseline **全部 NR** → 留空并标注“首次 1-shot 基线（Ours）”，禁止用别的 shot 填。
3. AnomalyDINO 的 MVTec/VisA 若拿到论文 PDF 原表，替换 † 转引。
