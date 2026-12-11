import pathlib

md = pathlib.Path(r"docs/tables/T1_big_table.md")
s = md.read_text(encoding="utf-8")
reps = [
    ("| | | MPDD | – | 75.8† | – | – | – | <u>69.0</u> |",
     "| | | MPDD | – | 75.8† | – | – | 69.0† | <u>69.0</u> |"),
    ("| | | MVTec LOCO | – | 75.8† | – | – | – | 73.6 |",
     "| | | MVTec LOCO | – | 75.8† | – | – | 73.6† | 73.6 |"),
    ("| | | MPDD | – | <u>90.4†</u> | – | – | – | **90.9** |",
     "| | | MPDD | – | <u>90.4†</u> | – | – | 90.9† | **90.9** |"),
    ("| | | MVTec LOCO | – | **88.3†** | – | – | – | <u>67.4</u> |",
     "| | | MVTec LOCO | – | **88.3†** | – | – | 67.4† | <u>67.4</u> |"),
    ("已报告 62/96 格（64.6%）", "已报告 66/96 格（68.8%）"),
    ("MVTec LOCO 两格 = 同一官方代码（60.3† / 69.5†）",
     "AP/AU-PRO 四格来自同一条 pinned 复跑（MPDD 69.0†/90.9†、LOCO 73.6†/67.4†）。MVTec LOCO 两格 = 同一官方代码（60.3† / 69.5†）"),
]
for a, b in reps:
    assert a in s, a[:40]
    s = s.replace(a, b)
md.write_text(s, encoding="utf-8", newline="")

sc = pathlib.Path(r"scripts/make_table_docx.py")
t = sc.read_text(encoding="utf-8")
reps2 = [
    ('("MPDD", "–", "75.8†b", "–", "–", "–", "69.0u")',
     '("MPDD", "–", "75.8†b", "–", "–", "69.0†", "69.0u")'),
    ('("MVTec LOCO", "–", "75.8†", "–", "–", "–", "73.6")',
     '("MVTec LOCO", "–", "75.8†", "–", "–", "73.6†", "73.6")'),
    ('("MPDD", "–", "90.4†u", "–", "–", "–", "90.9b")',
     '("MPDD", "–", "90.4†u", "–", "–", "90.9†", "90.9b")'),
    ('("MVTec LOCO", "–", "88.3†b", "–", "–", "–", "67.4u")',
     '("MVTec LOCO", "–", "88.3†b", "–", "–", "67.4†", "67.4u")'),
    ("已报告 62/96 格（64.6%）", "已报告 66/96 格（68.8%）"),
]
for a, b in reps2:
    assert a in t, a[:40]
    t = t.replace(a, b)
sc.write_text(t, encoding="utf-8", newline="")
print("filled")
