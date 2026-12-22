# R19–R180 · 分轮索引

[研究结论与复算方法](PROGRESS.md) · [文件清单](results/upgrade/manifest.csv) · [R1–R18](README.md)

标题标识每轮研究对象。方案仅说明预设目标，实测数字以结果表为准。没有可公开汇总表的轮次保留索引。源码列收录研究实现，部分历史脚本依赖未分发的特征和本地模块。

| 轮次 | 研究对象 | 汇总表 | 源码 |
|---|---|---|---|
| R19 | 单参考校准 | [analysis/Dedup/summary](results/upgrade/R19/analysis/Dedup/summary.csv) · [analysis/Free/summary](results/upgrade/R19/analysis/Free/summary.csv) | — |
| R20 | 供体路径 | [analysis/class_deltas](results/upgrade/R20/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R20/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R20/analysis/summary.csv) | [policy.py](../experiments/upgrade/R20/policy.py) |
| R21 | 供体能否通过独立区域的正常性检验 | [analysis/class_deltas](results/upgrade/R21/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R21/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R21/analysis/summary.csv) | — |
| R22 | 恢复量是否主要来自整张图共有的偏移 | [class_deltas](results/upgrade/R22/class_deltas.csv) · [contrasts](results/upgrade/R22/contrasts.csv) · [summary](results/upgrade/R22/summary.csv) | — |
| R23 | 缺陷恢复位置诊断 | [summary](results/upgrade/R23/summary.csv) | — |
| R24 | 复核 R21 中的简单对照 Global | [analysis/class_deltas](results/upgrade/R24/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R24/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R24/analysis/summary.csv) | [policy.py](../experiments/upgrade/R24/policy.py) |
| R25 | 两个分支的交叉消融 | [summary](results/upgrade/R25/summary.csv) | — |
| R26 | 整图高分中的空间选择性 | [summary](results/upgrade/R26/summary.csv) | — |
| R27 | 正常纹理的局部自匹配误差能否校准供体 | [analysis/class_deltas](results/upgrade/R27/analysis/class_deltas.csv) · [analysis/summary](results/upgrade/R27/analysis/summary.csv) | — |
| R28 | 分块交叉估计 | [analysis/class_deltas](results/upgrade/R28/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R28/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R28/analysis/summary.csv) | — |
| R29 | 共向残差 | [analysis/class_deltas](results/upgrade/R29/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R29/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R29/analysis/summary.csv) | — |
| R30 | 统一复核 | — | [policy.py](../experiments/upgrade/R30/policy.py) |
| R31 | 双分支空间对齐 | — | — |
| R32 | 去掉跨区共有变化后再判断供体代价 | [analysis/class_deltas](results/upgrade/R32/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R32/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R32/analysis/summary.csv) | — |
| R33 | 事后机制诊断，禁止用作预测 | [summary](results/upgrade/R33/summary.csv) | — |
| R34 | 检验跨层读出是否重复计算小模型证据 | [summary](results/upgrade/R34/summary.csv) | — |
| R35 | 跨空间块的重复结构见证 | [analysis/class_deltas](results/upgrade/R35/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R35/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R35/analysis/summary.csv) | — |
| R36 | 缺陷影响校准之后，分数真的会变吗 | [contrasts](results/upgrade/R36/contrasts.csv) · [summary](results/upgrade/R36/summary.csv) | — |
| R37 | 从偏移校正转向筛除缺少正常证据的供体 | [analysis/class_deltas](results/upgrade/R37/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R37/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R37/analysis/summary.csv) · [response_summary](results/upgrade/R37/response_summary.csv) · [screen_summary](results/upgrade/R37/screen_summary.csv) | — |
| R38 | 局部借用与整图错排 | [analysis/summary](results/upgrade/R38/analysis/summary.csv) | — |
| R39 | 原生全融合，17 个历史类别 | — | [policy.py](../experiments/upgrade/R39/policy.py) |
| R40 | 联合禁用导致的翻转，有多少来自候补供体 | [analysis/class_deltas](results/upgrade/R40/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R40/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R40/analysis/summary.csv) | — |
| R41 | 同图借用折扣的分块分位数对照 | — | [policy.py](../experiments/upgrade/R41/policy.py) |
| R42 | 单参考强基线复核 | [analysis/class_deltas](results/upgrade/R42/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R42/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R42/analysis/summary.csv) | — |
| R43 | 留中心邻域配准的实验复核 | [analysis/class_deltas](results/upgrade/R43/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R43/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R43/analysis/summary.csv) | — |
| R44 | 用一个通道组检索并预测未参与检索的另一组 | — | [policy.py](../experiments/upgrade/R44/policy.py) |
| R45 | ANoCo 在统一单参考特征上的强基线 | — | [policy.py](../experiments/upgrade/R45/policy.py) |
| R46 | 跨分辨率的残差预测 | — | — |
| R47 | 正常参考里的纹理与语义能否约束同图借用？ | [analysis/class_deltas](results/upgrade/R47/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R47/analysis/contrasts.csv) · [analysis/diagnostic_summary](results/upgrade/R47/analysis/diagnostic_summary.csv) · [analysis/edge_summary](results/upgrade/R47/analysis/edge_summary.csv) · [analysis/grid_summary](results/upgrade/R47/analysis/grid_summary.csv) · [analysis/summary](results/upgrade/R47/analysis/summary.csv) · [normal_summary](results/upgrade/R47/normal_summary.csv) | — |
| R48 | 单参考强基线的主干差异与重建差异 | — | [policy.py](../experiments/upgrade/R48/policy.py) |
| R49 | 交叉验证方向一致的借用 | — | [policy.py](../experiments/upgrade/R49/policy.py) |
| R50 | 正常候选方差的去偏检验 | [analysis/contrasts](results/upgrade/R50/analysis/contrasts.csv) · [analysis/null_summary](results/upgrade/R50/analysis/null_summary.csv) · [analysis/summary](results/upgrade/R50/analysis/summary.csv) | — |
| R51 | 把可由上下文解释的偏差从匹配残差中分离 | — | — |
| R52 | 同样相似的两个位置，跨层关系是否还能说明借用风险？ | [analysis/class_deltas](results/upgrade/R52/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R52/analysis/contrasts.csv) · [analysis/diagnostic_summary](results/upgrade/R52/analysis/diagnostic_summary.csv) · [analysis/donor_summary](results/upgrade/R52/analysis/donor_summary.csv) · [analysis/edge_summary](results/upgrade/R52/analysis/edge_summary.csv) · [analysis/grid_summary](results/upgrade/R52/analysis/grid_summary.csv) · [analysis/summary](results/upgrade/R52/analysis/summary.csv) | [donor.py](../experiments/upgrade/R52/donor.py) |
| R53 | 近邻借用能否经受未知面积的局部遮除 | — | — |
| R54 | 中心超额残差的增量检验 | [analysis/class_deltas](results/upgrade/R54/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R54/analysis/contrasts.csv) · [analysis/null_summary](results/upgrade/R54/analysis/null_summary.csv) · [analysis/peak_summary](results/upgrade/R54/analysis/peak_summary.csv) · [analysis/summary](results/upgrade/R54/analysis/summary.csv) | — |
| R55 | 用空间外部的同类结构估计正常偏差 | [analysis/class_deltas](results/upgrade/R55/analysis/class_deltas.csv) · [analysis/grid_summary](results/upgrade/R55/analysis/grid_summary.csv) · [analysis/summary](results/upgrade/R55/analysis/summary.csv) | — |
| R56 | 局部贡献归因 | [analysis/attribution_summary](results/upgrade/R56/analysis/attribution_summary.csv) · [analysis/features_summary](results/upgrade/R56/analysis/features_summary.csv) · [analysis/matched_summary](results/upgrade/R56/analysis/matched_summary.csv) | — |
| R57 | 保留异常总量，重新分配缺乏支持的局部高分 | [analysis/class_deltas](results/upgrade/R57/analysis/class_deltas.csv) · [analysis/contrasts](results/upgrade/R57/analysis/contrasts.csv) · [analysis/grid_summary](results/upgrade/R57/analysis/grid_summary.csv) · [analysis/summary](results/upgrade/R57/analysis/summary.csv) | — |
| R58 | 预测撤销同图匹配对正常图高分区域的影响 | [analysis/class_deltas](results/upgrade/R58/analysis/class_deltas.csv) · [analysis/grid_summary](results/upgrade/R58/analysis/grid_summary.csv) · [analysis/intervention_summary](results/upgrade/R58/analysis/intervention_summary.csv) · [analysis/normal_summary](results/upgrade/R58/analysis/normal_summary.csv) · [analysis/summary](results/upgrade/R58/analysis/summary.csv) | — |
| R59 | 照明扰动可解释多少局部异常 | — | — |
| R60 | 将 R57 的局部交换规则迁移到完整检测器 | — | — |
| R61 | 分离整图量纲与空间排序的受限重排 | — | [policy.py](../experiments/upgrade/R61/policy.py) |
| R62 | 冻结后换图，局部交换能否再次提升定位 | [analysis/summary](results/upgrade/R62/analysis/summary.csv) | — |
| R63 | Giant 单参考检测器在同类新图上的复验 | [analysis/summary](results/upgrade/R63/analysis/summary.csv) | — |
| R64 | 恢复在哪里，对定位有影响 | [analysis/summary](results/upgrade/R64/analysis/summary.csv) | — |
| R65 | 空间分块能保留更多缺陷响应，正常图高分也随之上升 | [analysis/contrasts](results/upgrade/R65/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R65/analysis/summary.csv) | — |
| R66 | 预先固定的 R61 全链复验 | — | — |
| R67 | 两个外区能否同时为一个供体提供低代价路径 | [analysis/summary](results/upgrade/R67/analysis/summary.csv) | — |
| R68 | 单参考 Giant 空间约束检验 | [analysis/summary](results/upgrade/R68/analysis/summary.csv) | — |
| R69 | 将跨区域路径解释为最弱一环 | [analysis/summary](results/upgrade/R69/analysis/summary.csv) | — |
| R70 | 单参考检测的同批强对照 | [analysis/summary](results/upgrade/R70/analysis/summary.csv) | — |
| R71 | 共同高分区的双分支约束 | [analysis/summary](results/upgrade/R71/analysis/summary.csv) | — |
| R72 | 共有高分区有区分力，为何没有稳定纠正排名 | — | — |
| R73 | 分开读出取得的收益有多少来自可靠借用 | — | — |
| R74 | 原生双分支的跨面板归因复查 | — | — |
| R75 | 两条分支共同支持的恢复位置是否可靠 | [analysis/effects](results/upgrade/R75/analysis/effects.csv) · [analysis/overlap_summary](results/upgrade/R75/analysis/overlap_summary.csv) · [analysis/summary](results/upgrade/R75/analysis/summary.csv) | — |
| R76 | 整图排名变化来自哪些区域 | [analysis/summary](results/upgrade/R76/analysis/summary.csv) | — |
| R77 | 扩大缺陷邻域后，整图排名变化来自多远 | [analysis/comparison](results/upgrade/R77/analysis/comparison.csv) · [analysis/summary](results/upgrade/R77/analysis/summary.csv) | — |
| R78 | 用外区锚点预测同图的正常偏移 | [analysis/summary](results/upgrade/R78/analysis/summary.csv) | — |
| R79 | 区分正常参考歧义与跨区预测误差 | [analysis/summary](results/upgrade/R79/analysis/summary.csv) | — |
| R80 | 分块检验借用双方共有的异常方向 | [analysis/summary](results/upgrade/R80/analysis/summary.csv) | — |
| R81 | 自由借用与分块限制之间还剩多少整图改善空间 | [summary](results/upgrade/R81/summary.csv) | — |
| R82 | 用其他区域的低分波动校正高分尾部 | [analysis/effects](results/upgrade/R82/analysis/effects.csv) · [analysis/summary](results/upgrade/R82/analysis/summary.csv) | — |
| R83 | Mirror | — | — |
| R84 | 同一张正常图能让五次参考都排错吗？ | [summary](results/upgrade/R84/summary.csv) | — |
| R85 | 单张参考的边界连通性与背景高分抑制 | [analysis/effects](results/upgrade/R85/analysis/effects.csv) · [analysis/summary](results/upgrade/R85/analysis/summary.csv) | — |
| R86 | 参考图背景 | — | — |
| R87 | 整图的平均改善掩盖了什么 | — | — |
| R88 | 让缺陷周围的结构判断高分区域是否属于产品 | — | — |
| R89 | 逐张留出正常图，能改变哪项结论 | [summary](results/upgrade/R89/summary.csv) | — |
| R90 | 人工平移后，其他象限能否恢复正常参考的背景权重？ | — | — |
| R91 | 用外区位移校正参考图的背景位置 | [analysis/effects](results/upgrade/R91/analysis/effects.csv) · [analysis/summary](results/upgrade/R91/analysis/summary.csv) | — |
| R92 | 保留轮次 | — | — |
| R93 | 固定后七层注意力来源，分离局部与环境变化 | [analysis/summary](results/upgrade/R93/analysis/summary.csv) | — |
| R94 | 更换参考图与查询图 | [analysis/cohort_summary](results/upgrade/R94/analysis/cohort_summary.csv) · [analysis/summary](results/upgrade/R94/analysis/summary.csv) | — |
| R95 | 复现原生单参考检测分支 | — | — |
| R96 | 换图后重放整个检测器 | [analysis/summary](results/upgrade/R96/analysis/summary.csv) | — |
| R97 | 单参考原生对照换图复验 | [analysis/summary](results/upgrade/R97/analysis/summary.csv) | — |
| R98 | 保留同一象限的注意力来源，能否兼顾识别与定位 | [analysis/summary](results/upgrade/R98/analysis/summary.csv) | — |
| R99 | 共同支持 | — | — |
| R100 | 限制局部借用，恢复量相同还会改善定位和识别吗？ | [analysis/budget_summary](results/upgrade/R100/analysis/budget_summary.csv) · [analysis/summary](results/upgrade/R100/analysis/summary.csv) | — |
| R101 | 同一参考的不同朝向能否提供局部正常对照 | [analysis/summary](results/upgrade/R101/analysis/summary.csv) | — |
| R102 | 保留轮次 | [analysis/summary](results/upgrade/R102/analysis/summary.csv) | — |
| R103 | 以正交变换跨区域估计正常变化 | [analysis/summary](results/upgrade/R103/analysis/summary.csv) | — |
| R104 | 完整双分支与等量、随机、直接折半的比较 | [analysis/summary](results/upgrade/R104/analysis/summary.csv) | — |
| R105 | 当可返还的总量不确定时，应该把分数返还给哪些图块 | — | — |
| R106 | 当可返还的总量不确定时，应该把分数返还给哪些图块 | — | — |
| R107 | 按局部借用强度估计正常响应 | [analysis/summary](results/upgrade/R107/analysis/summary.csv) | — |
| R108 | 按局部借用强度估计正常响应 | [analysis/summary](results/upgrade/R108/analysis/summary.csv) | — |
| R109 | 重复提高的究竟是哪些产品 | — | — |
| R110 | 外区近邻缺失能预报定位代价吗 | [summary](results/upgrade/R110/summary.csv) | — |
| R111 | 只纠正其他三个区域一致支持的色变 | — | — |
| R112 | 跨区逆色变能改善真实缺陷定位与识别吗 | — | — |
| R113 | 平移全部找对，换一张正常图后局部变化仍被压低 | [summary](results/upgrade/R113/summary.csv) | — |
| R114 | 按局部结构分组后，公共位移能否改善单参考检测 | [analysis/summary](results/upgrade/R114/analysis/summary.csv) | — |
| R115 | 单个平移向量的能力上限 | [analysis/summary](results/upgrade/R115/analysis/summary.csv) | — |
| R116 | 外区约束能否同时消除全局色变并保护局部特征 | [analysis/summary](results/upgrade/R116/analysis/summary.csv) | — |
| R117 | 切断接收区对供体的反馈后，检测是否改善？ | [analysis/contrasts](results/upgrade/R117/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R117/analysis/summary.csv) | — |
| R118 | 跨尺度背景一致性 | [analysis/summary](results/upgrade/R118/analysis/summary.csv) | — |
| R119 | 跨尺度背景一致性 | [analysis/summary](results/upgrade/R119/analysis/summary.csv) | — |
| R120 | 借走和保留的异常是否集中在同一窗口 | [analysis/summary](results/upgrade/R120/analysis/summary.csv) | — |
| R121 | 借走和保留的异常是否集中在同一窗口 | [analysis/summary](results/upgrade/R121/analysis/summary.csv) | — |
| R122 | 已算出的整图分数最多能修正多少错排 | [summary](results/upgrade/R122/summary.csv) | — |
| R123 | 只在缺陷内撤销同区借用能否挽回错排 | — | — |
| R124 | 相同面积移到别处，错排纠正还剩多少 | [summary](results/upgrade/R124/summary.csv) | — |
| R125 | 跨分支峰值能否标记需要保护的借用 | [analysis/summary](results/upgrade/R125/analysis/summary.csv) | — |
| R126 | 跨分支峰值能否标记需要保护的借用 | [analysis/summary](results/upgrade/R126/analysis/summary.csv) | — |
| R127 | 同产品异图掩码能解释多少排名改善？ | [summary](results/upgrade/R127/summary.csv) | — |
| R128 | 正常图也接受相同区域集合的干预时，净收益还剩多少 | [summary](results/upgrade/R128/summary.csv) | — |
| R129 | 正常图跨区覆盖不足对高峰的解释力 | [analysis/probe_summary](results/upgrade/R129/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R129/analysis/summary.csv) | — |
| R130 | 正常图跨区覆盖不足对高峰的解释力 | [analysis/probe_summary](results/upgrade/R130/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R130/analysis/summary.csv) | — |
| R131 | 特征方向和跨区强度变化 | [analysis/probe_summary](results/upgrade/R131/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R131/analysis/summary.csv) | — |
| R132 | 特征方向和跨区强度变化 | [analysis/probe_summary](results/upgrade/R132/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R132/analysis/summary.csv) | — |
| R133 | 出现循环的借用会带来更多有效的缺陷证据吗 | [analysis/summary](results/upgrade/R133/analysis/summary.csv) | — |
| R134 | 封存分数之间的排名上限 | — | — |
| R135 | 同一点跨朝向校准与部位区分 | [analysis/probe_summary](results/upgrade/R135/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R135/analysis/summary.csv) | — |
| R136 | 同一点跨朝向校准与部位区分 | [analysis/probe_summary](results/upgrade/R136/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R136/analysis/summary.csv) | — |
| R137 | 缺陷内部的借用能解释多少整图错排 | [contrasts](results/upgrade/R137/contrasts.csv) · [summary](results/upgrade/R137/summary.csv) | — |
| R138 | 借用来自哪里，候补是否改变了结论 | [effects](results/upgrade/R138/effects.csv) | — |
| R139 | 接收点在正常状态下的可借用量 | [analysis/probe_summary](results/upgrade/R139/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R139/analysis/summary.csv) | — |
| R140 | 接收点在正常状态下的可借用量 | [analysis/probe_summary](results/upgrade/R140/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R140/analysis/summary.csv) | — |
| R141 | 跨角度稳定的正常空间差异 | [analysis/probe_summary](results/upgrade/R141/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R141/analysis/summary.csv) | — |
| R142 | 跨角度稳定的正常空间差异 | [analysis/probe_summary](results/upgrade/R142/analysis/probe_summary.csv) · [analysis/summary](results/upgrade/R142/analysis/summary.csv) | — |
| R143 | 用另一层特征检验仿射重建 | [analysis/summary](results/upgrade/R143/analysis/summary.csv) | [model.py](../experiments/upgrade/R143/model.py) |
| R144 | 主动选择正常图高分区的代价 | [summary](results/upgrade/R144/summary.csv) | — |
| R145 | 三个外区都能提供更好的匹配时再撤销借用 | [analysis/summary](results/upgrade/R145/analysis/summary.csv) | — |
| R146 | 原生分支与热图固定后，整图排序能否重复提高 | [summary](results/upgrade/R146/summary.csv) | — |
| R147 | 跨象限校正整图共同尺度 | [analysis/summary](results/upgrade/R147/analysis/summary.csv) | — |
| R148 | 跨象限校正整图共同尺度 | [analysis/summary](results/upgrade/R148/analysis/summary.csv) | — |
| R149 | 主动选区导致的正常停借代价 | [analysis/cost_summary](results/upgrade/R149/analysis/cost_summary.csv) · [analysis/summary](results/upgrade/R149/analysis/summary.csv) | — |
| R150 | 主动选区导致的正常停借代价 | [analysis/cost_summary](results/upgrade/R150/analysis/cost_summary.csv) · [analysis/summary](results/upgrade/R150/analysis/summary.csv) | — |
| R151 | 外区预测范围以外的局部改变 | [analysis/signal_summary](results/upgrade/R151/analysis/signal_summary.csv) · [analysis/summary](results/upgrade/R151/analysis/summary.csv) | — |
| R152 | 外区预测范围以外的局部改变 | [analysis/signal_summary](results/upgrade/R152/analysis/signal_summary.csv) · [analysis/summary](results/upgrade/R152/analysis/summary.csv) | — |
| R153 | 同步相位扰动能否估计停借代价 | [analysis/cost_summary](results/upgrade/R153/analysis/cost_summary.csv) · [analysis/summary](results/upgrade/R153/analysis/summary.csv) | — |
| R154 | 单调调分的上界 | [summary](results/upgrade/R154/summary.csv) | [matching.py](../experiments/upgrade/R154/matching.py) |
| R155 | 扣除相同功率谱下的局部高峰 | [analysis/summary](results/upgrade/R155/analysis/summary.csv) | — |
| R156 | 用正常部件的预期差异重新搜索同图供体 | [analysis/summary](results/upgrade/R156/analysis/summary.csv) | — |
| R157 | 用外区共同支持的投影分离正常位移 | [analysis/summary](results/upgrade/R157/analysis/summary.csv) | — |
| R158 | 检验参考余空间里跨区重复的偏移方向 | — | — |
| R159 | 哪些错排改读出也没有用 | [summary](results/upgrade/R159/summary.csv) | — |
| R160 | 局部共同超阈值的条件期望对照 | [analysis/summary](results/upgrade/R160/analysis/summary.csv) | [model.py](../experiments/upgrade/R160/model.py) |
| R161 | 局部预测能利用本图信息，却加重了正常图高分误差 | [analysis/summary](results/upgrade/R161/analysis/summary.csv) | [model.py](../experiments/upgrade/R161/model.py) · [score.py](../experiments/upgrade/R161/score.py) |
| R162 | 正常件误差明显下降，主动拒绝的额外价值仍弱 | [analysis/summary](results/upgrade/R162/analysis/summary.csv) | [learn.py](../experiments/upgrade/R162/learn.py) · [proposal.py](../experiments/upgrade/R162/proposal.py) |
| R163 | 正常变化可以更准地预测，但本件外区和拒绝规则未带来稳定检测收益 | [analysis/summary](results/upgrade/R163/analysis/summary.csv) | [proposal.py](../experiments/upgrade/R163/proposal.py) |
| R164 | 空间核对能纠正多少分支冲突错排 | [analysis/summary](results/upgrade/R164/analysis/summary.csv) | — |
| R165 | 冻结 BB 与 R10 后，少查标签还能保留哪些采用决定？ | [analysis/summary](results/upgrade/R165/analysis/summary.csv) | — |
| R166 | 多参考条件下，何时可以安全采用检测器改动？ | [comparison](results/upgrade/R166/comparison.csv) · [external_audit](results/upgrade/R166/external_audit.csv) · [external_summary](results/upgrade/R166/external_summary.csv) | — |
| R167 | 单参考检测器改动的逐批采用审核 | [comparison](results/upgrade/R167/comparison.csv) · [external_summary](results/upgrade/R167/external_summary.csv) · [inference_cost](results/upgrade/R167/inference_cost.csv) | — |
| R168 | 没有独立运行目录 | — | — |
| R169 | 最早获批的检测改动，哪些答案必须重新核实？ | [anchor_summary](results/upgrade/R169/anchor_summary.csv) · [summary](results/upgrade/R169/summary.csv) | [check_linear.py](../experiments/upgrade/R169/check_linear.py) |
| R170 | 检测改动带来什么，审核又保住了什么？ | [comparison](results/upgrade/R170/comparison.csv) · [effects](results/upgrade/R170/effects.csv) · [factor_summary](results/upgrade/R170/factor_summary.csv) · [ff_factor_summary](results/upgrade/R170/ff_factor_summary.csv) · [ff_grid_summary](results/upgrade/R170/ff_grid_summary.csv) · [ff_summary](results/upgrade/R170/ff_summary.csv) · [grid_summary](results/upgrade/R170/grid_summary.csv) · [standalone_summary](results/upgrade/R170/standalone_summary.csv) · [summary](results/upgrade/R170/summary.csv) · [visual_summary](results/upgrade/R170/visual_summary.csv) | [factor.py](../experiments/upgrade/R170/factor.py) · [hull.py](../experiments/upgrade/R170/hull.py) · [screen.cpp](../experiments/upgrade/R170/screen.cpp) |
| R171 | 限制异常降分能否同时改善识别与定位 | [analysis/contrasts](results/upgrade/R171/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R171/analysis/summary.csv) | [method.py](../experiments/upgrade/R171/method.py) |
| R172 | 从单张正常参考分离照明与缺陷 | [analysis/contrasts](results/upgrade/R172/analysis/contrasts.csv) · [analysis/distance_summary](results/upgrade/R172/analysis/distance_summary.csv) · [analysis/margin_summary](results/upgrade/R172/analysis/margin_summary.csv) · [analysis/summary](results/upgrade/R172/analysis/summary.csv) | [distances.py](../experiments/upgrade/R172/distances.py) |
| R173 | 正常结构预测与固定预算下的视觉升级 | [analysis/contrasts](results/upgrade/R173/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R173/analysis/summary.csv) | [joint.py](../experiments/upgrade/R173/joint.py) |
| R174 | 两种检索分工与跨区变化估计 | [analysis/contrasts](results/upgrade/R174/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R174/analysis/summary.csv) | [match.py](../experiments/upgrade/R174/match.py) |
| R175 | 单参考下的局部光照校正 | [analysis/contrasts](results/upgrade/R175/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R175/analysis/summary.csv) | [shift.py](../experiments/upgrade/R175/shift.py) |
| R176 | 材质相关的正常变化能否提高真实检测效果 | [analysis/contrasts](results/upgrade/R176/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R176/analysis/summary.csv) · [comparison](results/upgrade/R176/comparison.csv) · [panel_comparison](results/upgrade/R176/panel_comparison.csv) | [boundary176.py](../experiments/upgrade/R176/boundary176.py) |
| R177 | 结构匹配与审核后的真实检测收益 | [analysis/contrasts](results/upgrade/R177/analysis/contrasts.csv) · [analysis/summary](results/upgrade/R177/analysis/summary.csv) | [policy.py](../experiments/upgrade/R177/policy.py) |
| R178 | 让审核通过的检测改动在产品队列里保留收益 | [extra_summary](results/upgrade/R178/extra_summary.csv) · [heat_summary](results/upgrade/R178/heat_summary.csv) · [summary](results/upgrade/R178/summary.csv) | [policy.py](../experiments/upgrade/R178/policy.py) · [lift.py](../experiments/upgrade/R178/lift.py) |
| R179 | 单参考工业异常检测的可靠升级与跨批排序 | [maps/summary](results/upgrade/R179/maps/summary.csv) · [queues/extra_summary](results/upgrade/R179/queues/extra_summary.csv) · [queues/summary](results/upgrade/R179/queues/summary.csv) · [utility/hit_summary](results/upgrade/R179/utility/hit_summary.csv) · [utility/summary](results/upgrade/R179/utility/summary.csv) | [freeze.py](../experiments/upgrade/R179/queues/freeze.py) |
| R180 | 单张正常参考下，选择升级能否减少退步、增加检出？ | [audit/comparison/batches](results/upgrade/R180/audit/comparison/batches.csv) · [audit/m2/comparison/batches](results/upgrade/R180/audit/m2/comparison/batches.csv) · [delivery/bill](results/upgrade/R180/delivery/bill.csv) · [validation](results/upgrade/R180/validation.csv) | [image_metrics.py](../experiments/upgrade/R180/image_metrics.py) · [bound.py](../experiments/upgrade/R180/ceiling/bound.py) |
