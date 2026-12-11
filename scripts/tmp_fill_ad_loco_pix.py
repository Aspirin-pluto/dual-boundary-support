import pathlib

md = pathlib.Path(r"docs/tables/T1_big_table.md")
s = md.read_text(encoding="utf-8")

# Image table LOCO row: keep 63.4 (full-set image AUROC), no change.
# Pixel table LOCO row: fill AnomalyDINO pixel 91.1 and AU-PRO 88.3.
old_pix = "| | | MVTec LOCO | 73.0 | – | **75.1** | – | 69.5† | <u>74.1</u> |"
new_pix = "| | | MVTec LOCO | 73.0 | 91.1† | **75.1** | – | 69.5† | <u>74.1</u> |"
assert old_pix in s
s = s.replace(old_pix, new_pix)

old_pro = "| | | MVTec LOCO | – | – | **75.1** | – | 69.5† | <u>74.1</u> |"
# careful: AU-PRO LOCO row differs from AUROC row; find by context of header
old_pro_line = "| | | MVTec LOCO | – | – | – | – | – | 67.4 |"
assert old_pro_line in s
s = s.replace(old_pro_line, "| | | MVTec LOCO | – | 88.3† | – | – | – | 67.4 |")

s = s.replace("已报告 60/96 格（62.5%）", "已报告 62/96 格（64.6%）")

s = s.replace(
    "MVTec LOCO 原文也未评；本仓复跑 image AUROC 63.4†、AP 75.8†。**LOCO 的 pixel 不报**：LOCO 只为结构异常提供掩码，而本数据副本每类只有 2–3 张掩码，不足算 pixel AUROC/PRO。",
    "MVTec LOCO 原文也未评；本仓复跑 image AUROC 63.4†、AP 75.8†（全集），pixel 91.1†、AU-PRO 88.3†（只对有掩码的结构异常子集计算；每类约 82–140 张无掩码的逻辑异常图被跳过，故 pixel 与人家的全集口径不同）。",
)
md.write_text(s, encoding="utf-8")

sc = pathlib.Path(r"scripts/make_table_docx.py")
t = sc.read_text(encoding="utf-8")
t = t.replace(
    '("MVTec LOCO", "73.0", "–", "75.1b", "–", "69.5†", "74.1u"),',
    '("MVTec LOCO", "73.0", "91.1†", "75.1b", "–", "69.5†", "74.1u"),',
)
t = t.replace(
    '("MVTec LOCO", "–", "–", "–", "–", "–", "67.4"),',
    '("MVTec LOCO", "–", "88.3†", "–", "–", "–", "67.4"),',
)
t = t.replace("已报告 60/96 格（62.5%）", "已报告 62/96 格（64.6%）")
t = t.replace(
    "LOCO pixel 不报：掩码只覆盖结构异常，本数据副本每类仅 2–3 张。",
    "LOCO pixel 只对有掩码的结构异常子集计算（每类约 82–140 张无掩码图被跳过）。",
)
sc.write_text(t, encoding="utf-8")
print("updated")
