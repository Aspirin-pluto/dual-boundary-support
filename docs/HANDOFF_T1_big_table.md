# 交接：大表（T1）· 2026-12-10

> 2026-12-10 18:40 更新：表已扩成 **4 数据集**（MVTec AD / VisA / MPDD / MVTec LOCO），5 篇对手 + Ours† 占位，逐列来源已写进表尾；见 `docs/tables/T1_big_table.md`（commit 7f6336e）。下面 D 组记录保留为历史。

## 你要做的一件事
按老师要求，产出**一张 comparison 大表（靶子）**。不跑实验；表只用已发表论文的一手数字。

## 老师要求（锚点）
- 表 = 近三年（2024–2026）顶会/顶刊经典方法 × 四个标准数据集 × image/pixel 指标；Ours 列 + Average 行；best/second 加粗下划线。
- 老师发的截图只是**表形参考**（方法列 × 数据集×指标行 + Ours 列），不是内容模板。
- 定位：表是"靶子"；探索实验只是 case study，不能当最终支撑。
- 完整要求与四问默认：`dual_boundary_support/repo/docs/TEACHER_REQUIREMENTS.md`。

## 已定（用户确认）
- 主赛道 = **1-shot 工业 AD（K=1）**；zero-shot 只作表形参考/附录。
- 主表工业-only；**医学块加不加——未决**（用户最后在问"我的有吗"，我答"没有，回加/不加"）。
- 不跑新实验；不猜数字；不混 protocol。

## 现状
- 表文件：`dual_boundary_support/repo/docs/tables/T1_big_table.md`（commit `9cab85a`）。
- 5 个方法：PromptAD (CVPR'24)、AnomalyDINO (WACV'25)、UniVAD (CVPR'25)、PFSRN (TASE'26)、SubspaceAD (CVPR'26) + Ours。
- MVTec/VisA 有数；BTAD/Real-IAD 多数 NR；Average = MVTec+VisA。
- 顶点：SubspaceAD 98.0/97.6（MVTec）、93.3/98.3（VisA）；PFSRN VisA image 96.0。
- Ours：97.0/96.9（MVTec）、88.5/98.0（VisA）、BTAD 92.4；ViT-S@448/7 views，**与对手 G@672/30 views 不可直接比**。

## 待办（按序）
1. 用户回"加/不加"医学块：加 = 只加 zero-shot 医学方法对照区（MVFA-AD 等；BrainMRI/Br35H/ClinicDB/Kvasir/ColonDB），Ours 留空。
2. 若加：补一手来源数字（TMI/arXiv）。
3. 表细节检查：Average 口径、bold/underline、年份/venue 列（已按老师表形）。
4. git push 仍待用户（本地 `9cab85a` 未推；沙箱无凭据，需用户在 Anaconda Prompt 跑 `git push origin main`）。

## 红线
- 不加实验、不猜数、不混 protocol。
- 老师截图是参考，不是模板。
