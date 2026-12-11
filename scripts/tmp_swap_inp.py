# -*- coding: utf-8 -*-
"""重建 T1 表：PFSRN -> INP-Former (CVPR'25)。md 与 docx 用同一份数据生成。"""
import pathlib

METHODS = [("PromptAD", "CVPR'24"), ("AnomalyDINO", "WACV'25"), ("UniVAD", "CVPR'25"),
           ("INP-Former", "CVPR'25"), ("SubspaceAD", "CVPR'26"), ("Ours", "baseline")]

# (dataset, [6 cells])  每格 (text, bold, underline)；None 表示 "–"
BLOCKS = [
    ("Image-level", "(AUROC)", [
        ("MVTec", [("94.6", 0, 0), ("96.6", 0, 0), ("97.8", 1, 0), ("96.6", 0, 0), ("97.1", 0, 1), ("97.0", 0, 0)]),
        ("VisA", [("86.9", 0, 0), ("87.4", 0, 0), ("93.5", 1, 0), ("91.4", 0, 0), ("93.4", 0, 1), ("87.8", 0, 0)]),
        ("MPDD", [("80.7", 1, 0), ("74.5\u2020", 0, 1), None, None, ("64.9\u2020", 0, 0), ("64.8", 0, 0)]),
        ("MVTec LOCO", [("71.2", 1, 0), ("63.4\u2020", 0, 0), ("71.0", 0, 1), None, ("60.3\u2020", 0, 0), ("62.4", 0, 0)]),
        ("Average", [("90.8", 0, 0), ("92.0", 0, 0), ("95.7", 1, 0), ("94.0", 0, 0), ("95.3", 0, 1), ("92.4", 0, 0)]),
    ]),
    ("Image-level", "(AP)", [
        ("MVTec", [("97.1", 0, 0), ("98.2", 0, 1), None, ("98.2", 0, 1), ("98.6", 1, 0), ("97.6", 0, 0)]),
        ("VisA", [("88.4", 0, 0), ("89.0", 0, 0), None, ("92.2", 0, 1), ("93.1", 1, 0), ("89.1", 0, 0)]),
        ("MPDD", [None, ("75.8\u2020", 1, 0), None, None, ("69.0\u2020", 0, 1), ("69.0", 0, 1)]),
        ("MVTec LOCO", [None, ("75.8\u2020", 1, 0), None, None, ("73.6\u2020", 0, 1), ("73.6", 0, 1)]),
        ("Average", [("92.8", 0, 0), ("93.6", 0, 0), None, ("95.2", 0, 1), ("95.9", 1, 0), ("93.4", 0, 0)]),
    ]),
    ("Pixel-level", "(AUROC)", [
        ("MVTec", [("95.9", 0, 0), ("96.8", 0, 0), ("96.5", 0, 0), ("97.0", 0, 1), ("97.5", 1, 0), ("96.9", 0, 0)]),
        ("VisA", [("96.7", 0, 0), ("97.8", 0, 0), ("98.2", 1, 0), ("96.3", 0, 0), ("98.2", 1, 0), ("98.0", 0, 1)]),
        ("MPDD", [("96.2", 0, 0), ("96.4\u2020", 0, 0), None, None, ("97.0\u2020", 1, 0), ("96.8", 0, 1)]),
        ("MVTec LOCO", [("73.0", 0, 0), ("91.1\u2020", 1, 0), ("75.1", 0, 1), None, ("69.5\u2020", 0, 0), ("74.1", 0, 0)]),
        ("Average", [("96.3", 0, 0), ("97.3", 0, 0), ("97.4", 0, 0), ("96.7", 0, 0), ("97.9", 1, 0), ("97.5", 0, 1)]),
    ]),
    ("Pixel-level", "(AU-PRO)", [
        ("MVTec", [("87.9", 0, 0), ("92.7", 0, 0), None, ("92.6", 0, 0), ("93.7", 1, 0), ("93.2", 0, 1)]),
        ("VisA", [("85.1", 0, 0), ("92.5", 0, 1), None, ("89.5", 0, 0), ("93.5", 1, 0), ("91.6", 0, 0)]),
        ("MPDD", [None, ("90.4\u2020", 0, 1), None, None, ("90.9\u2020", 1, 0), ("90.9", 1, 0)]),
        ("MVTec LOCO", [None, ("88.3\u2020", 1, 0), None, None, ("67.4\u2020", 0, 1), ("67.4", 0, 1)]),
        ("Average", [("86.5", 0, 0), ("92.6", 0, 1), None, ("91.1", 0, 0), ("93.6", 1, 0), ("92.4", 0, 0)]),
    ]),
]


def fmt(v, mode):
    if v is None:
        return "\u2013"
    text, b, u = v
    if mode == "md":
        t = text
        if b:
            t = "**" + t + "**"
        if u:
            t = "<u>" + t + "</u>"
        return t
    return text + ("b" if b else "") + ("u" if u else "")


# ---------- md ----------
md = pathlib.Path(r"docs/tables/T1_big_table.md")
lines = md.read_text(encoding="utf-8").splitlines()
head = lines[:6]
# 更新表头
head[-1] = "| Domain | Metric | Dataset | PromptAD<br>(CVPR'24) | AnomalyDINO<br>(WACV'25) | UniVAD<br>(CVPR'25) | INP-Former<br>(CVPR'25) | SubspaceAD<br>(CVPR'26) | Ours<br>(baseline) |"
sep = "|---|---|---|---|---|---|---|---|---|"
rows = []
for i, (kind, sub, data) in enumerate(BLOCKS):
    for j, (ds, cells) in enumerate(data):
        left = "Industrial" if (i == 0 and j == 0) else ""
        metric = f"{kind}<br>{sub}" if j == 0 else ""
        vals = " | ".join(fmt(c, "md") for c in cells)
        rows.append(f"| {left} | {metric} | {ds} | {vals} |")
new_table = "\n".join(head + [sep] + rows)

text = md.read_text(encoding="utf-8")
start = text.index("| Domain |")
end = text.index("\n\n**注**")
tail = text[end:]
text = text[:start] + new_table + tail
text = text.replace("已报告 66/96 格（68.8%）", "已报告 74/96 格（77.1%）")
text = text.replace("PFSRN (TASE'26) §V；", "INP-Former (CVPR'25) 附录 Table S6（1-shot：96.6/98.2/97.0/92.6、91.4/92.2/96.3/89.5）；")
text = text.replace("UniVAD/PFSRN 原文无 AP/PRO", "UniVAD 原文无 AP/PRO")
text = text.replace(
    "- **PFSRN (IEEE TASE 2026, vol.23, 5953–5967)**：image-only：MVTec 97.8、VisA 96.0、MPDD 88.3；pixel 在付费墙 Table II，未取到；backbone 未公开；无 AP/PRO。",
    "- **INP-Former (CVPR'25)**：附录 Table S6（1-shot，官方代码 github.com/luow23/INP-Former）：MVTec 96.6/98.2/97.0/92.6、VisA 91.4/92.2/96.3/89.5（I-AUROC/I-AP/P-AUROC/AU-PRO）；MPDD/LOCO 原文未评。")
md.write_text(text, encoding="utf-8", newline="")

# ---------- docx ----------
sc = pathlib.Path(r"scripts/make_table_docx.py")
t = sc.read_text(encoding="utf-8")
s0 = t.index("METHODS = [")
s1 = t.index("NUM_FONT = ")
parts = ["METHODS = ["]
for name, venue in METHODS:
    parts.append(f'    ("{name}", "{venue}"),')
parts.append("]\n")
names = ["IMAGE", "IMAGE_AP", "PIXEL", "PIXEL_PRO"]
for bi, (kind, sub, data) in enumerate(BLOCKS):
    parts.append(f"{names[bi]} = [")
    for ds, cells in data:
        vals = ", ".join('"' + fmt(c, "docx") + '"' for c in cells)
        parts.append(f'    ("{ds}", {vals}),')
    parts.append("]\n")
new_block = "\n".join(parts) + "\n"
t = t[:s0] + new_block + t[s1:]
t = t.replace("已报告 66/96 格（68.8%）", "已报告 74/96 格（77.1%）")
sc.write_text(t, encoding="utf-8", newline="")
print("built")
