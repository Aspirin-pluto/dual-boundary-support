# Table 1 · 单参考工业异常检测与定位（%）

[PDF](Table_1_BB.pdf) · [Excel](Table_1_BB.xlsx) · [逐格来源](../../research/results/R195/sources.csv) · [评测协议](../../research/R195.md) · [早期 PCA 表](T1_big_table.md)

**BB 进度 · 2026-12-23 14:13 北京时间**　CPU 特征完成 13/38 类，完整评分 0/38 类。每类 5 次独立单参考。整套数据的类别和参考都齐全后才填分。

Average 仅对 MVTec AD 与 VisA 等权平均。† 为本项目运行官方代码的结果，其他对照沿用文献值。横线表示缺报，待测表示尚未完成评测。

| 指标 | 数据集 | PromptAD | AnomalyDINO | UniVAD | INP-Former | SubspaceAD | **Ours · BB** |
|---|---|---:|---:|---:|---:|---:|---:|
| Image AUROC | MVTec AD | 94.6 | 96.6 | 97.8 | 96.6 | 97.1 | 待测 |
| Image AUROC | VisA | 86.9 | 87.4 | 93.5 | 91.4 | 93.4 | 待测 |
| Image AUROC | MPDD | 80.7 | 74.5† | – | – | 64.9† | 待测 |
| Image AUROC | MVTec LOCO | 71.2 | 63.4† | 71.0 | – | 60.3† | 待测 |
| Image AUROC | **Average** | 90.8 | 92.0 | 95.7 | 94.0 | 95.3 | 待测 |
| Image AP / AUPR | MVTec AD | 97.1 | 98.2 | – | 98.2 | 98.6 | 待测 |
| Image AP / AUPR | VisA | 88.4 | 89.0 | – | 92.2 | 93.1 | 待测 |
| Image AP / AUPR | MPDD | – | 75.8† | – | – | 68.2† | 待测 |
| Image AP / AUPR | MVTec LOCO | – | 75.8† | – | – | 76.0† | 待测 |
| Image AP / AUPR | **Average** | 92.8 | 93.6 | – | 95.2 | 95.9 | 待测 |
| Pixel AUROC | MVTec AD | 95.9 | 96.8 | 96.5 | 97.0 | 97.5 | 待测 |
| Pixel AUROC | VisA | 96.7 | 97.8 | 98.2 | 96.3 | 98.2 | 待测 |
| Pixel AUROC | MPDD | 96.2 | 96.4† | – | – | 97.0† | 待测 |
| Pixel AUROC | MVTec LOCO | 73.0 | 90.6† | 75.1 | – | 69.5† | 待测 |
| Pixel AUROC | **Average** | 96.3 | 97.3 | 97.4 | 96.7 | 97.9 | 待测 |
| AU-PRO | MVTec AD | 87.9 | 92.7 | – | 92.6 | 93.7 | 待测 |
| AU-PRO | VisA | 85.1 | 92.5 | – | 89.5 | 93.5 | 待测 |
| AU-PRO | MPDD | – | 90.4† | – | – | 89.3† | 待测 |
| AU-PRO | MVTec LOCO | – | 79.2† | – | – | 61.9† | 待测 |
| AU-PRO | **Average** | 86.5 | 92.6 | – | 91.1 | 93.6 | 待测 |

BB 采用 AP 与 AU-PRO@30%。PromptAD、SubspaceAD 的对应图像指标为 AUPR。LOCO 掩码范围及不同论文的评测流程有差异，表中不做跨协议排名。开发样本上的 AU-PRO@1% 不进入本表。
