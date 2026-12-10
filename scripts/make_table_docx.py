# -*- coding: utf-8 -*-
"""生成老师格式的 Table 1（DOCX）。数据与 docs/tables/T1_big_table.md 一致。"""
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

# (dataset, PromptAD, AnomalyDINO, UniVAD, PFSRN, SubspaceAD, Ours)
# 数字后缀：b=bold（该行最优），u=underline（次优）
IMAGE = [
    ("MVTec", "94.6", "96.6", "97.8u", "97.8u", "98.0b", "97.0"),
    ("VisA", "86.9", "87.4", "93.5u", "96.0b", "93.3", "88.5"),
    ("MPDD", "80.7u", "–", "–", "88.3b", "–", "–"),
    ("MVTec LOCO", "71.2b", "–", "71.0u", "–", "–", "–"),
    ("Average", "90.8", "92.0", "95.7u", "96.9b", "95.7u", "92.8"),
]
PIXEL = [
    ("MVTec", "95.9", "96.8", "96.5", "–", "97.6b", "96.9u"),
    ("VisA", "96.7", "97.8", "98.2u", "–", "98.3b", "98.0"),
    ("MPDD", "96.2", "–", "–", "–", "–", "–"),
    ("MVTec LOCO", "73.0u", "–", "75.1b", "–", "–", "–"),
    ("Average", "96.3", "97.3", "97.4", "–", "98.0b", "97.5u"),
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


def add_bottom_border(cell, sz="12"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    el = OxmlElement("w:bottom")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), sz)
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")
    borders.append(el)


def add_top_border(cell, sz="12"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    el = OxmlElement("w:top")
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


def cell_margins(table, top=40, bottom=40, left=60, right=60):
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
r = p.add_run("1-shot anomaly detection and localization performance on industrial datasets.")
set_run_font(r, size=10, bold=True)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(6)
r = p.add_run("Image-level and pixel-level AUROC are reported in percentage. "
              "The best and second-best results are highlighted in bold and underlined, respectively.")
set_run_font(r, size=9)

table = doc.add_table(rows=11, cols=9)
table.alignment = 1  # center
set_table_borders(table)
cell_margins(table)
table.autofit = False

widths = [Cm(2.0), Cm(3.0), Cm(3.4), Cm(2.55), Cm(2.55), Cm(2.55), Cm(2.55), Cm(2.55), Cm(2.55)]

# 表头
headers = ["Domain", "Metric", "Dataset"] + [f"{n}\n{v}" for n, v in METHODS]
for j, h in enumerate(headers):
    if j < 3:
        write_cell(table.cell(0, j), h, size=8.5, bold=True)
    else:
        name, venue = METHODS[j - 3]
        cell = table.cell(0, j)
        p = clear_cell(cell)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(name)
        set_run_font(r, size=8.5, bold=True)
        r = p.add_run("\n" + venue)
        set_run_font(r, size=7.5, bold=False)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    add_bottom_border(table.cell(0, j), sz="12")

# 数据行
def fill_block(rows, metric_text, row_start):
    for i, row in enumerate(rows):
        ridx = row_start + i
        ds = row[0]
        write_cell(table.cell(ridx, 2), ds, size=8.5, bold=(ds == "Average"))
        for k in range(6):
            val = row[1 + k]
            bold = val.endswith("b")
            under = val.endswith("u")
            text = val[:-1] if (bold or under) else val
            write_cell(table.cell(ridx, 3 + k), text, size=8.5, bold=bold, underline=under)
        if ds == "Average":
            add_top_border(table.cell(ridx, 0), sz="6")
            add_top_border(table.cell(ridx, 1), sz="6")
            add_top_border(table.cell(ridx, 2), sz="6")
            for k in range(6):
                add_top_border(table.cell(ridx, 3 + k), sz="6")

fill_block(IMAGE, "Image-level", 1)
fill_block(PIXEL, "Pixel-level", 6)

# 合并 Domain（1-10）与 Metric（1-5, 6-10）
d = table.cell(1, 0).merge(table.cell(10, 0))
write_cell(d, "Industrial", size=8.5)

m1 = table.cell(1, 1).merge(table.cell(5, 1))
write_cell(m1, "Image-level\n(AUROC)", size=8.5)

m2 = table.cell(6, 1).merge(table.cell(10, 1))
write_cell(m2, "Pixel-level\n(AUROC)", size=8.5)

# Ours 列浅灰底
for ridx in range(0, 11):
    shade(table.cell(ridx, 8))

# 列宽
for row in table.rows:
    for j, cell in enumerate(row.cells):
        cell.width = widths[j]

# 表下注释
notes = [
    ("注：粗体 = 该行最优；下划线 = 次优（同分同标；只有一个报告值时不标）。"
     "– = 原文未报告/未评估（不是 0）。Average = MVTec + VisA 两数据集均值。", 8),
    ("来源：PromptAD (CVPR'24) 正文 Table 3/4 + 附录 E Table 9；AnomalyDINO (WACV'25) Table 2/3；"
     "UniVAD (CVPR'25) Table 1；PFSRN (IEEE TASE'26) §V（pixel 在付费墙 Table II）；"
     "SubspaceAD (CVPR'26) camera-ready 摘要（arXiv 正文 97.1/97.5 与摘要 98.0/97.6 不一致，正文需加注）。", 7.5),
    ("Ours 为本仓库 1-shot 基线（ViT-S/14 @448、7 视图、1 seed），不是论文方法；MPDD/LOCO 未跑。"
     "与老师参考表的差异：zero-shot→1-shot；无医学块；每格仅 AUROC（原文多不报 AP/PRO）。", 7.5),
]
for text, size in notes:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4 if size == 8 else 1)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(text)
    set_run_font(r, size=size, cn=True)

doc.save(OUT)
print("saved", OUT)
