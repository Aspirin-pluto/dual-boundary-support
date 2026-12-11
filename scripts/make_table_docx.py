# -*- coding: utf-8 -*-
"""生成老师格式的 Table 1（DOCX）。数据与 docs/tables/T1_big_table.md 一致。

工业块：1-shot，5 个方法；医学块：zero-shot，3 个方法（WinCLIP/VAND/AnomalyCLIP）。
数字后缀：b=bold（该行最优），u=underline（次优）。
"""
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT = r"docs\tables\T1_big_table.docx"

METHODS = [
    ("PromptAD", "CVPR'24"),
    ("AnomalyDINO", "WACV'25"),
    ("UniVAD", "CVPR'25"),
    ("PFSRN", "TASE'26"),
    ("SubspaceAD", "CVPR'26"),
    ("Ours", "baseline"),
]

# 6 个值：PromptAD, AnomalyDINO, UniVAD, PFSRN, SubspaceAD, Ours
IMAGE = [
    ("MVTec", "94.6", "96.6", "97.8u", "97.8u", "98.0b", "97.0"),
    ("VisA", "86.9", "87.4", "93.5u", "96.0b", "93.3", "87.8"),
    ("MPDD", "80.7u", "–", "–", "88.3b", "64.9†", "64.8"),
    ("MVTec LOCO", "71.2b", "–", "71.0u", "–", "60.3†", "62.4"),
    ("Average", "90.8", "92.0", "95.7u", "96.9b", "95.7u", "92.4"),
]
PIXEL = [
    ("MVTec", "95.9", "96.8", "96.5", "–", "97.6b", "96.9u"),
    ("VisA", "96.7", "97.8", "98.2u", "–", "98.3b", "98.0"),
    ("MPDD", "96.2", "–", "–", "–", "97.0†b", "96.8u"),
    ("MVTec LOCO", "73.0", "–", "75.1b", "–", "69.5†", "74.1u"),
    ("Average", "96.3", "97.3", "97.4u", "–", "98.0b", "97.5"),
]

NUM_FONT = "Times New Roman"
CN_FONT = "宋体"


def set_run_font(run, size=8.5, bold=False, underline=False, cn=False):
    run.font.name = NUM_FONT if not cn else CN_FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.underline = underline
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), CN_FONT)
    rFonts.set(qn("w:ascii"), NUM_FONT if not cn else CN_FONT)
    rFonts.set(qn("w:hAnsi"), NUM_FONT if not cn else CN_FONT)


def clear_cell(cell):
    for p in list(cell.paragraphs)[1:]:
        p._element.getparent().remove(p._element)
    p = cell.paragraphs[0]
    for r in list(p.runs):
        r._element.getparent().remove(r._element)
    return p


def write_cell(cell, text, size=8.5, bold=False, underline=False, align=WD_ALIGN_PARAGRAPH.CENTER,
               cn=False, space=0):
    p = clear_cell(cell)
    p.alignment = align
    p.paragraph_format.space_before = Pt(space)
    p.paragraph_format.space_after = Pt(space)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold, underline=underline, cn=cn)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_border(cell, edge, sz="12"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    el = OxmlElement("w:" + edge)
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), sz)
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")
    borders.append(el)


def shade(cell, fill="F2F2F2"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "12")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    for edge in ("left", "right", "insideH", "insideV"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def cell_margins(table, top=40, bottom=40, left=50, right=50):
    tblPr = table._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for edge, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:w"), str(val))
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    tblPr.append(mar)


doc = Document()
sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(1.5)
sec.top_margin = Cm(1.2)
sec.bottom_margin = Cm(1.2)

style = doc.styles["Normal"]
style.font.name = NUM_FONT
style.font.size = Pt(9)
style.element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)

# 标题
p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(2)
r = p.add_run("Table 1: ")
set_run_font(r, size=10, bold=True)
r = p.add_run("1-shot industrial anomaly detection and localization performance.")
set_run_font(r, size=10, bold=True)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(6)
r = p.add_run("Image-level and pixel-level AUROC are reported in percentage. "
              "The best and second-best results are highlighted in bold and underlined, respectively.")
set_run_font(r, size=9)

N_ROWS = 1 + len(IMAGE) + len(PIXEL)  # 11
N_COLS = 3 + len(METHODS)  # 9
table = doc.add_table(rows=N_ROWS, cols=N_COLS)
table.alignment = 1
set_table_borders(table)
cell_margins(table, left=30, right=30)
table.autofit = False

# 总宽必须留在页面可用宽度内（29.7 - 2*1.5 = 26.7cm），并显式固定列宽：
# 只设 cell.width 不够，Word 会沿用默认 tblGrid（每列等宽 2.22cm × 12 + 边距 → 溢出页面，右侧列被裁掉）。
widths = [Cm(1.6), Cm(2.2), Cm(2.8)] + [Cm(3.1)] * len(METHODS)

# 固定布局 + 表宽 + 网格列宽（三处一致，Word/LibreOffice 才不会重新分配）
tblPr = table._tbl.tblPr
layout = OxmlElement("w:tblLayout")
layout.set(qn("w:type"), "fixed")
tblPr.append(layout)
tblW = OxmlElement("w:tblW")
tblW.set(qn("w:w"), str(sum(int(round(w.cm / 2.54 * 1440)) for w in widths)))
tblW.set(qn("w:type"), "dxa")
tblPr.append(tblW)
for j, w in enumerate(widths):
    table.columns[j].width = w

# 表头
for j in range(3):
    write_cell(table.cell(0, j), ["Domain", "Metric", "Dataset"][j], size=8.5, bold=True)
    add_border(table.cell(0, j), "bottom", sz="12")
for k, (name, venue) in enumerate(METHODS):
    cell = table.cell(0, 3 + k)
    p = clear_cell(cell)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(name)
    set_run_font(r, size=7.5, bold=True)
    r = p.add_run("\n" + venue)
    set_run_font(r, size=6.5, bold=False)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    add_border(cell, "bottom", sz="12")


def fill_block(rows, row_start):
    for i, row in enumerate(rows):
        ridx = row_start + i
        ds = row[0]
        write_cell(table.cell(ridx, 2), ds, size=8.5, bold=(ds == "Average"))
        for k in range(len(METHODS)):
            val = row[1 + k]
            bold = val.endswith("b")
            under = val.endswith("u")
            text = val[:-1] if (bold or under) else val
            write_cell(table.cell(ridx, 3 + k), text, size=8.5, bold=bold, underline=under)
        if ds == "Average":
            for j in range(N_COLS):
                add_border(table.cell(ridx, j), "top", sz="6")


r0 = 1
fill_block(IMAGE, r0)
fill_block(PIXEL, r0 + len(IMAGE))

# 合并 Domain（只有一个工业块）
d1 = table.cell(1, 0).merge(table.cell(N_ROWS - 1, 0))
write_cell(d1, "Industrial", size=8.5)

# 合并 Metric
def merge_metric(start, count, text):
    m = table.cell(start, 1).merge(table.cell(start + count - 1, 1))
    write_cell(m, text, size=8.5)

merge_metric(1, len(IMAGE), "Image-level\n(AUROC)")
merge_metric(1 + len(IMAGE), len(PIXEL), "Pixel-level\n(AUROC)")

# Ours 列浅灰底
for ridx in range(N_ROWS):
    shade(table.cell(ridx, N_COLS - 1))

for row in table.rows:
    for j, cell in enumerate(row.cells):
        cell.width = widths[j]

notes = [
    ("注：粗体 = 该行最优；下划线 = 次优（同分同标；只有一个报告值时不标）。"
     "– = 原文未报告/未评估（不是 0）。† = 本仓库用官方代码复跑（非原文数字）。"
     "Average = 该块内已报告数据集均值；"
     "工业块 = MVTec + VisA（MPDD/LOCO 覆盖不足，不进均值）。"
     "已报告 37/48 格（77%），缺口均为对手原文未报告；AP / AU-PRO 见 Table 1b。", 7.5),
    ("协议：全部为 1-shot（K=0 实测失败 0.31–0.58，降级为 1-shot）。", 7.5),
    ("来源：PromptAD (CVPR'24) 正文 Table 3/4 + 附录 E Table 9；AnomalyDINO (WACV'25) Table 2/3；"
     "UniVAD (CVPR'25) Table 1；PFSRN (IEEE TASE'26) §V（pixel 在付费墙 Table II）；"
     "SubspaceAD (CVPR'26) camera-ready 摘要（arXiv 正文 97.1/97.5 与摘要 98.0/97.6 不一致，正文需加注）；"
     "SubspaceAD 的 MPDD 两格为本仓库用官方代码复跑（L/14@256、1-shot、30 视图、seed 42；image 4/6 类 < 0.5，"
     "已用 max 聚合复测排除聚合法问题）；LOCO 两格同为官方代码复跑（60.3/69.5）。", 7.5),
    ("Ours 为本仓库 1-shot 基线，唯一 pinned 命令：DINOv2-base/14 @448、层 -1..-8、k=1、aug7（1 张正常图 + 7 个增强视图）、"
     "PCA ev 0.99、seed 42、官方代码 third_party/SubspaceAD；五数据集同一命令：MVTec 97.03/96.94、VisA 87.77/97.99、"
     "MPDD 64.76/96.82、LOCO 62.39/74.12（BTAD 94.21/97.51 未进本表）；1 seed，不是论文方法。", 7.5),
]
for text, size in notes:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    set_run_font(r, size=size, cn=True)

doc.save(OUT)
print("saved", OUT)

# ---------------- Table 1b：AP / AU-PRO ----------------
doc.add_page_break()
p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(10)
p.paragraph_format.space_after = Pt(2)
r = p.add_run("Table 1b: ")
set_run_font(r, size=9, bold=True)
r = p.add_run("Image-level AP and pixel-level AU-PRO（只列原文报告者）。")
set_run_font(r, size=9, bold=True)

APRO = [
    ("PromptAD", "MVTec", "97.1", "87.9"),
    ("PromptAD", "VisA", "88.4", "85.1"),
    ("AnomalyDINO", "MVTec", "98.2", "92.7"),
    ("AnomalyDINO", "VisA", "89.0", "92.5"),
    ("SubspaceAD (arXiv v2)", "MVTec", "98.6", "93.7"),
    ("SubspaceAD (arXiv v2)", "VisA", "93.1", "93.5"),
    ("Ours (baseline)", "MVTec", "97.6b", "93.2b"),
    ("Ours (baseline)", "VisA", "89.1b", "91.6b"),
    ("Ours (baseline)", "MPDD", "69.0b", "90.9b"),
    ("Ours (baseline)", "MVTec LOCO", "73.6b", "67.4b"),
]
t2 = doc.add_table(rows=1 + len(APRO), cols=4)
t2.alignment = 1
set_table_borders(t2)
cell_margins(t2, left=30, right=30)
t2.autofit = False
w2 = [Cm(5.6), Cm(4.4), Cm(3.6), Cm(3.8)]
for j, w in enumerate(w2):
    t2.columns[j].width = w
for j, txt in enumerate(["Method", "Dataset", "Image AP", "Pixel AU-PRO"]):
    write_cell(t2.cell(0, j), txt, size=8.5, bold=True)
    add_border(t2.cell(0, j), "bottom", sz="12")
for i, (m, ds, ap, pro) in enumerate(APRO):
    ridx = 1 + i
    write_cell(t2.cell(ridx, 0), m, size=8.5)
    write_cell(t2.cell(ridx, 1), ds, size=8.5)
    for j, val in ((2, ap), (3, pro)):
        bold = val.endswith("b")
        write_cell(t2.cell(ridx, j), val[:-1] if bold else val, size=8.5, bold=bold)
for row in t2.rows:
    for j, cell in enumerate(row.cells):
        cell.width = w2[j]

p = doc.add_paragraph()
p.paragraph_format.space_before = Pt(3)
r = p.add_run("Table 1b 注：UniVAD (CVPR'25) 主表只有 AUC、PFSRN (TASE'26) 付费墙且摘要无 AP/PRO → 记 NR，不列入。"
              "SubspaceAD 的 AP/PRO 取自 arXiv v2 同一张表（该表 AUROC 为 97.1/97.5，与本表 camera-ready 的 98.0/97.6 属不同版本；"
              "camera-ready 未给 AP/PRO），故单独标 “arXiv v2”。PromptAD 的 AP/PRO 在附录 F Table 15–18（subset-wise AUPR/PRO），"
              "正文 Table 1/4 只有 AUROC；AnomalyDINO 在 Table 2/3 主表直接给 AP+PRO。Ours 为本文 1-shot 基线（pinned 命令见主表注），"
              "AP = image AUPR、AU-PRO = pixel per-region overlap。")
set_run_font(r, size=7.5, cn=True)
doc.save(OUT)
