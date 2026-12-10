# 老师要求（长期锚点，后续所有工作以此为准）

> 来源：老师语音转写（2026-12-09 12:59 开会；2026-12-10 用户重发）+ 老师发的参考大表截图 + 2026-12-10 用户澄清。
> 本文件是记忆锚点，用于避免大模型幻觉与上下文失效。改动本文件需先经用户确认。
> 参考大表截图 = 一张 zero-shot AD 的 Table 1（方法列 WinCLIP/VAND/AnomalyCLIP/MVFA-AD/AdaCLIP/AA-CLIP/AF-CLIP/MoE-CLIP/DP-AD(Ours)，数据集 MVTec/VisA/BTAD/DAGM/DTD + BraTS2021/RESC/ClinicDB/Kvasir/ColonDB，指标 image AUROC/AP + pixel AUROC/PRO，最后 Ours 列与 Average 行，best/second-best 加粗下划线，红圈圈住 Ours 列与 Average 行）。**它只是表形参考，不是内容模板。**

## 一、目标（分两层）

- **近期（约一周）**：collect 一张 comparison 大表，作为“靶子”。
- **远期（选题/论文）**：找到一个能 beat 大多数近三年（2024–2026）顶会已发表方法的方法；用消融实验证实几个 components，并合起来。
- **定位**：探索性实验 / 阶段报告只是 case study / ablation，是讨论佐证，**不能作为最终支撑**。

## 二、老师对“大表”的真实要求（2026-12-10 澄清后，以此为准）

1. 内容范围：近三年（2024/2025/2026）在 **anomaly detection / image anomaly（含医学异常检测）** 方向、**有针对性的、广泛在使用的经典方法**。
2. 数据集：**标准数据集**（不用自己爬）；**先明确数据集，再明确 baseline**；可以是医学异常检测。
3. baseline：近几年与 anomaly detection / image anomaly 相关的经典方法。
4. 表形：方法列 × 数据集×指标行 + Ours 列 + Average 行 + bold/underline（来自截图）。
5. 阶段目标：**现在只做大表（靶子）；performance 调整是之后的事，暂不定 beat 阈值。**
6. 一周交付（用户已确认）：**大表 + 3 个候选 idea 的一页分析**。

## 三、关于“1-shot”的重要澄清（修正幻觉风险）

- **“1-shot”不是老师原话。** 它是此前围绕导师审计稿（Dual_Sided_Boundary_Support_Synthesis for Visual Anomaly Detection）沿用下来的框架假设 + 已跑基线（MVTec/VisA/BTAD 1-shot）时锁定的设定，属于此前会话的历史设定，**不是老师今天的要求**。
- 处理：把 shot 数从“既定前提”降级为“待定变量”。等数据集 + baseline 清单明确后，再根据近三年主流 protocol 决定主表口径。**未经老师确认，不再自称“1-shot 赛道”。**

## 四、参考截图的角色

- 保留：方法列 × 数据集×指标行、Ours 列、Average 行、bold/underline 视觉约定。
- 不保留：截图里的 zero-shot 方法行、医学数据集具体行、DP-AD 的数字（DP-AD 是对方论文的 Ours，不是我们）。
- 截图里的方法（WinCLIP/VAND/AnomalyCLIP/MVFA-AD/AdaCLIP/AA-CLIP/AF-CLIP/MoE-CLIP/DP-AD）只是 zero-shot/医学方向的候选池参考，不是主表内容；是否纳入需按“近三年、广泛使用、与我们方向相关”再筛。

## 五、下一步（先数据集 → 再 baseline → 再定表形）

1. 产出“数据集候选清单”：近三年 anomaly/image anomaly 方向广泛使用的标准数据集（含医学），标注领域、规模、是否公开下载、是否本 repo 已有数据。
2. 产出“baseline/方法候选清单”：2024–2026 顶会/顶刊经典方法，标注 venue / backbone / protocol / 有无官方代码 / 在选定数据集上的 image AUROC·AP + pixel AUROC·PRO（能查到多少列多少，不编造）。
3. 两张清单交用户确认 → 定表形（选哪几个数据集、哪些方法、shot 口径）。
4. 再填 Ours 列。

## 六、当前证据状态（快照，2026-12-10）

- 机制负结果：完成（C1/C1b/P1/P1b/P2/C2/v6 + official supports 4 设置）。
- 基线：此前按“1-shot 假设”跑了 MVTec 97.03 / VisA 88.50 / BTAD 92.38（该数字是否直接进主表待定，因 shot 口径未定）。
- 表：未搭（只有 t1–t4 与混 protocol 的 leaderboard）。
- 正方法：未找到。
- 待修 A4 问题：SubspaceAD venue/backbone/数字、our re-run 标签、70% 池子、protocol 混排。

## 七、已确认 / 待确认

- 已确认：一周交付 = 大表 + 3 个候选 idea 一页分析；现在只做大表，不定 beat 阈值；数据集=标准数据集（可含医学）；baseline=近三年 anomaly/image anomaly 经典方法。
- 待确认：主表最终选哪几个数据集（等候选清单出来后用户勾选）；shot 口径（不预设 1-shot，待数据集/baseline 明确后定）；医学异常检测是否进主表还是仅作候选。

## 八、最新进展（2026-12-10）

- 数据集决定（用户授权我按“广泛使用”定）：**主表工业 = MVTec AD / VisA / BTAD / Real-IAD**（MVTec LOCO 作逻辑异常可选列）；**医学 = 仅候选，不进主表**（用户原话“医学先候选”）。
- 关键近邻发现：**UniVAD v2**（[arXiv:2606.29714](https://arxiv.org/abs/2606.29714)，2026-06，中科院自动化所+华为）= “Unified Visual Anomaly Detection via **Support-Conditioned Boundary Construction**”，即“**双侧支持条件边界构造**”，与我们的 “dual-sided boundary support” 几乎同名同方向；protocol = **1N-shot 与 1N+1A-shot**（1N=固定正常支持，1A=额外一个异常参考）；六数据集 MVTec-AD / VisA / MVTec LOCO / BrainMRI / LiverCT / RESC；mean image AUC：UniVAD 83.0 → UniVAD v2 84.5（1N）→ 85.7（1N+1A）；MVTec-AD-SS 96.2 image / 96.9 pixel。目前是 arXiv（未顶会），**必须作为最近邻/定位对象处理**，不能漏引用。
- 候选 baseline（待用户勾选）：few-shot/训练无关 = SubspaceAD(CVPR26) / AnomalyDINO(WACV25) / UniVAD(CVPR25) / PromptAD(CVPR24) / InCTRL(NeurIPS24) / PFSRN(IEEE26) / IIPAD(2025)；zero-shot = WinCLIP(CVPR23) / AnomalyCLIP(ICLR24) / AdaCLIP(ECCV24) / AA-CLIP(CVPR25) / AF-CLIP(ACM MM25) / MoECLIP(CVPR26) / FB-CLIP(CVPR26)；训练重建 = Dinomaly / AnomalyMoE；医学 = MVFA-AD(TMI24)。
- 建议主表 = 6 个 few-shot 工业方法 + Ours（SubspaceAD/UniVAD/AnomalyDINO/PromptAD/InCTRL/PFSRN）；zero-shot 与 UniVAD v2、医学进“相关比较/附录”或作定位对象。

## 九、关于 “-shot 如何确定”（2026-12-10 明确，历史事实）

- 定义：**K-shot = 每个目标类别在测试/推理时给模型几张正常参考图**（K=0 即 zero-shot；K=1/2/4 即 few-shot；UniVAD v2 的 1N/1N+1A = 1 张正常参考 + 可选 1 张异常参考）。
- 我们当前 K=1 的来历（历史事实，**非老师原话**）：我们的方法 = **源域训练 + 目标域冻结**——源类 pcb1-4 的 train 正常图 → 记忆库，目标类只用 K 张正常 train 图。实测 **K=0（零参考）失败**：图级 AUROC 0.31–0.58，比随机还差 → 主协议降为 **1-shot**；K=1 基座图级 0.801 / 像素 0.930；K=4 放附录（历史决策记录）。
- 关键矛盾：老师发的参考大表是 **zero-shot**（“Table 1: Zero-shot anomaly detection and localization performance on industrial and medical datasets”，方法 WinCLIP/VAND/AnomalyCLIP/MVFA-AD/AdaCLIP/AA-CLIP/AF-CLIP/MoE-CLIP/DP-AD）。我们当前方法是 **1-shot**，二者 protocol 不同。
- 待与用户/老师确认：主表走 **1-shot**（zero-shot 表只作表形参考），还是要改成 **zero-shot**（我们方法 K=0 目前做不到）。未确认前，不把主表混进 zero-shot 方法（避免 A4 protocol 混排）。

## 十、shot 口径已定（2026-12-10，用户回 “A”）

- 主表走 **1-shot（严格 K=1）**；老师 zero-shot 表只作表形参考。
- 主表 baseline 短名单 = 严格报 K=1 的方法（SubspaceAD / UniVAD / AnomalyDINO / PromptAD / PFSRN，逐篇核实 K=1 与四数据集覆盖，agent-1 进行中）；UniVAD（CVPR25，标题 Few-shot，报 1-normal-shot，待核实协议后进主表）；InCTRL（NeurIPS24，K=4）不进 K=1 主表。
- zero-shot（WinCLIP 等）、医学、UniVAD v2 进“相关比较/附录”或作定位对象，不参与主表 Ours 排名。
- 数据集主表 = MVTec AD / VisA / BTAD / Real-IAD；BTAD/Real-IAD 在文献中 1-shot 基本空白，缺失即留空标注“首次 1-shot 基线”，不得用其他 shot / 训练无关数字填充。
