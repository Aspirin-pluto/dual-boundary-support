# 代码入口

| 近期任务 | 实现 | 仓库根目录下的离线检查 |
|---|---|---|
| 四数据集单参考评测 | [检测、封存和评估](benchmark/R195/) | `python scripts/repro/verify_r195.py` |
| 100 对误报与漏检 | [核对与人工复核模板](review/R194/verify.py) | `python experiments/review/R194/verify.py` |
| 审核与复检共用预算 | [暂缓询问和成本计算](decision/R187-R193/) | `python scripts/repro/verify_r187_r193.py` |

[R19–180 代码与结果](../research/ROUNDS.md) · [复核说明](../research/PROGRESS.md)

[主页](../README.md) · [指标与样本](../research/PROTOCOL.md) · [实验记录](../research/README.md)

## 轻量运行

在根目录用 `python -m src.single_reference` 运行 [NumPy 实现](../src/single_reference.py)。它在合成向量上演示一个特征层的候选筛选和一幅图的回填。`donor_maps` 接收查询与正常参考的 H×W×C 数组。`recover` 接收五张同尺寸的二维热图，依次返回 Dedup 和等量 Mass。示例省略特征提取、双层归一化、热图渲染与整图聚合。合成输出只用于检查规则。

| 模块 | 实际研究代码 | 输入或前提 |
|---|---|---|
| 边界与支持 | [核心库](../src/) · [配置](../configs/) · [运行脚本](../scripts/) | 见[早期实验指南](../docs/boundary-study.md) |
| 整图读出与子空间 | [读出](gate0_image_agg/) · [基线](gate1_strongbase/) · [局部子空间](local_subspace/) | 数据集索引与固定特征 |
| 冻结检测器 | [代码与依赖](frozen_detector/) | DINOv2 权重、正常参考和图像缓存 |
| SmallBoth | [双层读出](single_reference/R11/smallboth.py) | 两层组的 32×32×384 归一化特征与 Free 分数 |
| 热图实验 | [R13](single_reference/R13/) · [R14](single_reference/R14/) · [R17](single_reference/R17/) | GPU worker、策略、指标和汇总脚本 |
| 供体机制 | [R15](single_reference/R15/topology.py) · [R16](single_reference/R16/diverse.py) · [R18](single_reference/R18/counts.py) | 预先计算的两层特征和评估缓存 |
| 审核 | [R9](review/R9/) · [R10](review/R10/) | 冻结预测、批次和查询预算，部分算子使用 C++ |

## 环境与数据来源

- 最小复核脚本只需 Python 3.11+。单元测试和示例需要 NumPy。旧版根目录依赖文件服务于早期实验。
- [冻结环境](frozen_detector/requirements.txt)描述后期 Linux 推理依赖。实际 GPU 实验使用 Python 3.12.3、PyTorch 2.5.1+cu121 和 NVIDIA A40。后期原始脚本依赖预先封存的特征、记录及工作目录。`worker.py` 需要将 `forward`、`reuse`、`native_tools` 加入模块路径。部分原始绘图脚本使用 Windows 中文字体。
- 研究记录以[协议](../research/PROTOCOL.md)中的复核范围为准。不要将原始实验脚本直接作为包导入，它们可能在模块加载时读取本地目录并运行。
- 数据请依各提供方的条款获取。包括 MVTec AD、MVTec AD 2、VisA、MPDD、MVTec LOCO AD 和 Real-IAD。请在复用时保留相应数据和模型的引用。
- [SubspaceAD](https://github.com/CLendering/SubspaceAD) 与 [AnomalyDINO](https://github.com/dammsi/AnomalyDINO) 在 T1 和 R17 的配置不同。T1 的 † 为指定数据集官方代码复跑，R17 采用同特征适配。SmallBoth 和 Dedup 额外使用小模型，计算量也不同。冻结代码保留了 [SubspaceAD 和 LocalSubspaceAD 许可文件](frozen_detector/sources/base/external12/lpca/source/)。
