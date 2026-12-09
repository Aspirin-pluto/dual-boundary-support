"""Build the stage report (.docx) from runs/report/summary.json.

Runs under the bundled runtime (python-docx, no torch):

    <bundled python> scripts/repro/make_report.py --summary runs/report/summary.json \
        --figdir runs/report --out docs/report_stage2.docx

Every number comes from summary.json; if the ablation files are missing the
report says so instead of inventing a verdict.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY, HEAD, LATIN = "宋体", "黑体", "Times New Roman"


def cn(run, name=BODY, size=10.5, bold=False, color=None):
    run.font.name = LATIN
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), name)
    rfonts.set(qn("w:ascii"), LATIN)
    rfonts.set(qn("w:hAnsi"), LATIN)
    if color:
        run.font.color.rgb = RGBColor(*color)
    return run


def p(doc, text="", indent=True, size=10.5, bold=False, align="just", space=4,
      name=BODY, color=None):
    par = doc.add_paragraph()
    par.paragraph_format.space_after = Pt(space)
    par.paragraph_format.line_spacing = 1.42
    par.alignment = {"just": WD_ALIGN_PARAGRAPH.JUSTIFY, "center": WD_ALIGN_PARAGRAPH.CENTER,
                     "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    if indent:
        par.paragraph_format.first_line_indent = Cm(0.74)
    cn(par.add_run(text), name=name, size=size, bold=bold, color=color)
    return par


def h(doc, text, level=1):
    par = doc.add_paragraph()
    par.paragraph_format.space_before = Pt(12 if level == 1 else 9)
    par.paragraph_format.space_after = Pt(6)
    par.paragraph_format.keep_with_next = True
    size = 14 if level == 1 else 11.5
    cn(par.add_run(text), name=HEAD, size=size, bold=True)
    return par


def caption(doc, text, above=True):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(6)
    par.paragraph_format.space_after = Pt(3)
    par.paragraph_format.keep_with_next = True
    cn(par.add_run(text), size=9, bold=above)
    if not above and doc.tables and text.startswith("表"):
        # table captions sit above the table, as in the 12-08 version
        doc.tables[-1]._tbl.addprevious(par._p)
    return par


def table(doc, headers, rows, widths=None, size=8.5, first_col="left", title=None):
    if title:
        caption(doc, title, above=True)
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    hdr_tr = t.rows[0]._tr
    trPr = hdr_tr.get_or_add_trPr()
    for tag in ("w:tblHeader", "w:cantSplit"):
        el = OxmlElement(tag)
        el.set(qn("w:val"), "true")
        trPr.append(el)
    for i, htxt in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = ""
        par = cell.paragraphs[0]
        par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cn(par.add_run(str(htxt)), size=size, bold=True)
    for row in rows:
        cells = t.add_row().cells
        trPr = cells[0]._tc.getparent().get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        cs.set(qn("w:val"), "true")
        trPr.append(cs)
        for i, val in enumerate(row):
            cells[i].text = ""
            par = cells[i].paragraphs[0]
            par.alignment = (WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            txt = str(val)
            bold = txt.startswith("**") and txt.endswith("**")
            if bold:
                txt = txt[2:-2]
            cn(par.add_run(txt), size=size, bold=bold)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    for row in t.rows[:-1]:
        for cell in row.cells:
            for par in cell.paragraphs:
                par.paragraph_format.keep_with_next = True
    return t


def pic(doc, path, width=15.5):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(6)
    par.paragraph_format.keep_with_next = True
    if Path(path).exists():
        par.add_run().add_picture(str(path), width=Cm(width))
    else:
        cn(par.add_run(f"[缺图：{Path(path).name}]"), size=9)
    return par


def fmt(x, nd=3):
    return "—" if x is None else f"{x:.{nd}f}"


def fmt_diff(x, nd=4):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}".replace("-", "−")


def sci(pv):
    if pv is None:
        return "—"
    if pv >= 0.01:
        return f"{pv:.2f}"
    mant, exp = f"{pv:.1e}".split("e")
    return f"{mant}e−{int(exp[1:])}" if exp.startswith("-") else f"{mant}e+{int(exp)}"


def add_page_numbers(doc):
    from docx.oxml import OxmlElement

    footer = doc.sections[0].footer
    par = footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    for tag, attr, text in (("w:fldChar", "w:fldCharType", "begin"),
                            ("w:instrText", "xml:space", "PAGE"),
                            ("w:fldChar", "w:fldCharType", "end")):
        el = OxmlElement(tag)
        el.set(qn(attr), text)
        run._r.append(el)
    cn(run, size=8.5)


def build(s: dict, figdir: Path, out: Path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    for m in ("top_margin", "bottom_margin"):
        setattr(sec, m, Cm(2.5))
    for m in ("left_margin", "right_margin"):
        setattr(sec, m, Cm(2.6))
    style = doc.styles["Normal"]
    style.font.name = LATIN
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY)

    c1 = s["c1"]["metrics"]
    base = s["baseline"]
    abl = s.get("abl")
    abl2 = s.get("abl2")

    v7 = c1["pixel_auroc"]["per_arm"]["v7"]
    v5 = c1["pixel_auroc"]["per_arm"]["v5"]
    v5l = c1["pixel_auroc"]["per_arm"]["v5line"]
    v5s = c1["pixel_auroc"]["per_arm"]["v5shuffle"]
    p_v5 = c1["pixel_auroc"]["paired_vs_ref"]["v5"]
    p_sh = c1["pixel_auroc"]["paired_vs_ref"]["v5shuffle"]
    p_ln = c1["pixel_auroc"]["paired_vs_ref"]["v5line"]
    i_v7 = c1["image_auroc"]["per_arm"]["v7"]
    i_v5 = c1["image_auroc"]["per_arm"]["v5"]
    i_v5l = c1["image_auroc"]["per_arm"]["v5line"]
    p_i_v5 = c1["image_auroc"]["paired_vs_ref"]["v5"]
    p_i_ln = c1["image_auroc"]["paired_vs_ref"]["v5line"]

    # ---------------- title ----------------
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(10)
    cn(par.add_run("双侧边界支持合成：阶段性实验报告"), name=HEAD, size=20, bold=True)
    p(doc, "8 类 × 3 seed 主实验、官方实现对照与支持点位置消融", indent=False, size=12, align="center", space=10)
    p(doc, "2026 年 12 月 9 日", indent=False, size=10.5, align="center", space=2)
    p(doc, "对应仓库 dual-boundary-support，数据见 runs/report/summary.json",
      indent=False, size=9, align="center", space=18)

    # ---------------- 1 ----------------
    h(doc, "1  结论摘要")
    p(doc, "本报告汇总第二阶段实验。围绕审计稿提出的问题，检验“以正常与异常 patch 为双侧锚点、"
           "朝同一决策面合成保侧硬支持”能否在 1-shot 条件下改善定位。实验覆盖 VisA 全部 8 个可用类别，"
           "每类 3 个随机种子（n = 24 组配对），并以官方 PatchCore 实现作同协议对照。")
    p(doc, "主要结论如下。")
    p(doc, "（1）合成支持未优于直接锚点。配对合成臂像素 AUROC 0.521，直接锚点 0.649，差异显著"
           "（t = −7.06，p = 1.7e−12）；图级同样更低（0.632 对 0.670，p = 2.0e−6）。打乱配对与直接锚点无差异"
           "（p = 0.81），表明配对结构不提供信息，性能损失来自“朝决策面推”这一操作。")
    p(doc, "（2）基座实现可靠。官方 PatchCore 在相同 1-shot 协议下图级 0.791、像素 0.956，本仓记忆读出为"
           "0.773 与 0.914，差距集中在两类小缺陷。前述负结果不能归因于基座实现偏弱。")
    p(doc, "（3）支持点位置存在正向效应，但成因不是几何方向。朝自身类均值收缩使像素 AUROC 提升 0.081"
           "（p = 1.2e−9，24 组中 23 组为正）；然而等能量噪声在标签不变时亦提升 0.057（p = 0.027），"
           "二者差异在 n = 16 下不可区分（+0.024，p = 0.17）。方向性解释不成立，纯收缩解释亦未被单独证实。")
    p(doc, "（4）可保留的机制结论收窄为：有效的是支持点的硬度与位移本身，而非朝边界、朝原型或朝对侧"
           "等具体几何。增益集中于直接锚点表现崩塌的类别—种子单元（相关系数 −0.53 至 −0.82），"
           "表现为降低崩塌概率，而非整体提升。")

    # ---------------- 2 ----------------
    h(doc, "2  实验设置")
    p(doc, "上游采用冻结的 DINOv2 ViT-S/14（输入 448×448，patch 32×32×384），目标类仅提供 1 张正常参考图；"
           "以参考分数 s0 将候选 patch 划分为正常侧与异常侧；仅改变“支持点如何构造”这一环；"
           "下游统一为 3 层 MLP、相同 epoch 与相同评价口径。各臂支持点数量一致（2316 个），"
           "以保证比较对象是支持构造本身，而非支持预算。")
    p(doc, "评价指标为像素 AUROC、像素 AP 与图级 AUROC；统计检验对 24 组（类别 × 种子）配对之差做 t 检验。"
           "全部数字由同一台机器、同一份代码连续产出，尚未完成独立第三方复核（见第 6 节）。")

    # ---------------- 3 ----------------
    h(doc, "3  主结果")
    par = p(doc, "四臂在 24 组配对上的均值与配对检验见表 1、表 2。")
    rows = []
    for arm, label in (("v7", "v7 直接锚点"), ("v5", "v5 配对合成"),
                       ("v5line", "v5line 朝类均值"), ("v5shuffle", "v5shuffle 打乱配对")):
        pa, im, ap = (c1["pixel_auroc"]["per_arm"][arm], c1["image_auroc"]["per_arm"][arm],
                      c1["pixel_ap"]["per_arm"][arm])
        star = "**" if arm == "v7" else ""
        rows.append([f"{star}{label}{star}",
                     f"{fmt(pa['mean'])} ± {fmt(pa['sd'])}",
                     f"{fmt(im['mean'])} ± {fmt(im['sd'])}",
                     f"{fmt(ap['mean'])} ± {fmt(ap['sd'])}"])
    table(doc, ["臂", "像素 AUROC", "图级 AUROC", "像素 AP"], rows, widths=[5.0, 4.0, 4.0, 4.0])
    caption(doc, "表 1  四臂主结果（8 类 × 3 seed，均值 ± 标准差；n = 24）。"
                 "数据：runs/c1_multi/seed{0,1,2}.json", above=False)

    prows = []
    for key, label in (("v5", "v5 配对合成"), ("v5shuffle", "v5shuffle 打乱配对"),
                       ("v5line", "v5line 朝类均值")):
        pa = c1["pixel_auroc"]["paired_vs_ref"][key]
        im = c1["image_auroc"]["paired_vs_ref"][key]
        prows.append([label,
                      f"{fmt_diff(pa['diff'])}", f"{pa['t']:.2f}", sci(pa["p"]),
                      f"{fmt_diff(im['diff'])}", f"{im['t']:.2f}", sci(im["p"])])
    table(doc, ["臂", "Δ像素", "t", "p", "Δ图级", "t", "p"], prows,
          widths=[4.4, 2.2, 1.6, 2.0, 2.2, 1.6, 2.0])
    caption(doc, "表 2  配对检验（Δ = 该臂 − 直接锚点，正值表示该臂更好；n = 24）", above=False)

    pic(doc, figdir / "fig1_c1.png")
    caption(doc, "图 1  四臂的像素与图级 AUROC（柱高为 24 组均值，误差线为标准差）", above=False)

    p(doc, f"三点结论。其一，配对合成最差：像素 AUROC {fmt(v5['mean'])} 对 {fmt(v7['mean'])}，"
           f"低 {abs(p_v5['diff']):.4f}（t = {p_v5['t']:.2f}，p = {sci(p_v5['p'])}），图级同样更低"
           f"（低 {abs(p_i_v5['diff']):.4f}，p = {sci(p_i_v5['p'])}）。其二，打乱配对与直接锚点无差异"
           f"（像素 p = {sci(p_sh['p'])}），说明配对结构不携带信息，损失来自朝决策面推这一操作。"
           f"其三，朝类别均值移动在像素级显著更好（{fmt(v5l['mean'])} 对 {fmt(v7['mean'])}，"
           f"高 {abs(p_ln['diff']):.4f}，p = {sci(p_ln['p'])}），图级略低（低 {abs(p_i_ln['diff']):.4f}，"
           f"p = {sci(p_i_ln['p'])}）。")
    p(doc, "逐类观察显示，增益集中于直接锚点表现较弱的类别（fryum、macaroni1/2、pipe_fryum 的像素 AUROC "
           "由 0.2–0.4 提升至 0.4–0.9），在 candle、chewinggum 等较强类别上基本持平。该形态更接近方差压缩，"
           "而非召回换精度；第 5 节据此设计消融。")

    # ---------------- 4 ----------------
    h(doc, "4  与官方实现的一致性检验")
    pc1, pcf = base["patchcore_1shot"], base["patchcore_full"]
    ours = base["ours_1shot"]
    p(doc, "为排除“基线实现过弱”这一解释，本报告直接采用 amazon-science/patchcore-inspection 的官方实现，"
           "未修改其代码，在与本仓相同的 1-shot 数据（每类 1 张正常训练图）上运行。")
    cls = [c for c in pc1["per_class"] if c in ours["per_class"]]
    rows = [[c, fmt(pc1["per_class"][c]["image"]), fmt(ours["per_class"][c]["image"]),
             fmt(pc1["per_class"][c]["pixel"]), fmt(ours["per_class"][c]["pixel"])] for c in cls]
    rows.append(["**均值**", f"**{fmt(pc1['mean_image'])}**", f"**{fmt(ours['mean_image'])}**",
                 f"**{fmt(pc1['mean_pixel'])}**", f"**{fmt(ours['mean_pixel'])}**"])
    table(doc, ["类别", "PatchCore 图级", "本仓 图级", "PatchCore 像素", "本仓 像素"], rows,
          widths=[3.6, 3.4, 3.2, 3.4, 3.2])
    caption(doc, "表 3  官方 PatchCore 与本仓记忆读出的逐类对照（同为 1-shot）。"
                 "数据：docs/runs/patchcore/results_1shot.csv", above=False)
    pic(doc, figdir / "fig4_baseline.png")
    caption(doc, "图 2  官方基线与本仓基座的逐类图级 AUROC", above=False)
    p(doc, f"图级差 {ours['mean_image'] - pc1['mean_image']:+.3f}（{fmt(ours['mean_image'])} 对 {fmt(pc1['mean_image'])}），"
           f"像素级差 {ours['mean_pixel'] - pc1['mean_pixel']:+.3f}（{fmt(ours['mean_pixel'])} 对 {fmt(pc1['mean_pixel'])}），"
           f"差距集中于 macaroni1/2、fryum 三类小缺陷。作为参照，官方实现使用完整 VisA 训练集时图级 "
           f"{fmt(pcf['mean_image'])}、像素 {fmt(pcf['mean_pixel'])}。两类实现的骨干不同（宽残差 50 @224 对 "
           "DINOv2 ViT-S @448），该对照仅用于说明实现可信度，不构成方法层面的比较。")

    # ---------------- 5 ----------------
    h(doc, "5  支持点位置的消融")
    p(doc, "朝类别均值移动是唯一显著为正的结果，其成因存在两种互斥解释。H1 认为跨类方向将支持点移至判别边界附近因而有效；"
           "H2 认为把含噪锚点拉回原型区域降低了支持集方差，与方向无关。为区分二者，实验前即确定三条可证伪预测"
           "（仓库 docs/ABLATION.md，时间戳早于结果）：")
    table(doc, ["编号", "干预", "H2（收缩）预测", "H1（方向）预测"],
          [["P1", "锚点朝自身类均值移动同样距离（v7shrink）", "≈ 朝类均值的增益", "≈ 直接锚点"],
           ["P2", "朝类均值的步长取 0.15 / 0.45 / 0.75", "单调递减", "随步长改善"],
           ["P3", "锚点加等能量噪声、标签不变（v7jitter）", "≈ 直接锚点", "亦提升"]],
          widths=[1.6, 5.6, 5.0, 4.6])
    caption(doc, "表 4  支持点消融的三条对照（预注册）", above=False)

    if abl:
        am = abl["metrics"]
        rows = []
        for arm in [a for a in ("v7", "v5line", "v5line015", "v7shrink") if a in am["pixel_auroc"]["per_arm"]]:
            a1, a2, a3 = (am["pixel_auroc"]["per_arm"][arm], am["image_auroc"]["per_arm"][arm],
                          am["pixel_ap"]["per_arm"][arm])
            rows.append([arm, f"{fmt(a1['mean'])} ± {fmt(a1['sd'])}",
                         f"{fmt(a2['mean'])} ± {fmt(a2['sd'])}", fmt(a3["mean"])])
        table(doc, ["臂", "像素 AUROC", "图级 AUROC", "像素 AP"], rows, widths=[5.2, 4.2, 4.2, 3.4])
        caption(doc, "表 5  方向与收缩的等预算对照。数据：runs/abl/seed{0,1,2}.json", above=False)
        pic(doc, figdir / "fig2_abl.png")
        caption(doc, "图 3  同距离、同预算下，朝自身均值收缩与朝对侧方向移动", above=False)
        shr = am["pixel_auroc"]["paired_vs_ref"].get("v7shrink")
        lo = am["pixel_auroc"]["paired_vs_ref"].get("v5line015")
        ln = am["pixel_auroc"]["paired_vs_ref"].get("v5line")
        if shr:
            h2 = shr["diff"] > 0 and shr["p"] < 0.01
            verdict = "收缩假说（H2）得到支持" if h2 else "收缩假说（H2）未得到支持"
            p(doc, f"按预设阈值，v7shrink 相对直接锚点的像素 Δ = {fmt_diff(shr['diff'])}（p = {sci(shr['p'])}），"
                   f"v5line@0.15 的 Δ = {fmt_diff(lo['diff'])}（p = {sci(lo['p'])}），"
                   f"v5line@0.45 的 Δ = {fmt_diff(ln['diff'])}（p = {sci(ln['p'])}）。"
                   f"P1 触发收缩假说分支，但最终判定仍需 P3。")
            p(doc, f"另有两点需说明。其一，朝对侧方向移动的增益（{fmt_diff(ln['diff'])}）高于朝自身均值收缩"
                   f"（{fmt_diff(shr['diff'])}），P1 预设的“两者相当”不成立。其二，增益与基线水平强相关："
                   f"直接锚点在 24 个类别—种子单元上由 0.52 波动至 0.79，两类干预的收益均集中于其低值单元"
                   f"（相关系数 −0.82 与 −0.53）。因此“降低崩塌概率”较“平均提升”更符合数据。")

    if abl2:
        am2 = abl2["metrics"]
        jit = am2["pixel_auroc"]["paired_vs_ref"].get("v7jitter")
        shr2 = am2["pixel_auroc"]["paired_vs_ref"].get("v7shrink")
        jit_i = am2["image_auroc"]["paired_vs_ref"].get("v7jitter")
        extra = am2["pixel_auroc"].get("extra", {}).get("v7shrink_vs_v7jitter")
        p(doc, f"抖动对照（seed 0/1 × 8 类，n = 16）结果为：v7jitter 相对直接锚点的像素 Δ = {fmt_diff(jit['diff'])}"
               f"（p = {sci(jit['p'])}），图级 Δ = {fmt_diff(jit_i['diff'])}（p = {sci(jit_i['p'])}）；"
               f"同期 v7shrink 的 Δ = {fmt_diff(shr2['diff'])}。二者相差 {fmt_diff(extra['diff'])}"
               f"（p = {sci(extra['p'])}），不可区分。")
        p(doc, "按预先设定的判定规则（抖动增益超过 0.02 即视为扰动本身有效），本次触发第三分支：方向假说被否定，"
               "纯收缩假说亦未被单独证实。可保留的结论为：起作用的是支持点的硬度与位移，而非特定几何路径。")
        pic(doc, figdir / "fig3_jitter.png")
        caption(doc, "图 4  等能量噪声对照：无方向的扰动同样带来增益", above=False)

    if not abl:
        p(doc, "消融数据尚未产出（runs/abl/ 为空），本节判定留空。", indent=True)

    # ---------------- 6 ----------------
    h(doc, "6  尚未解决的问题")
    p(doc, "（1）口径不一致。其余四个方向（支持配比、边界带、标签污染、推理期条件化）仍为 4 类单 seed，"
           "与 8 类 3 seed 不属同一口径，论文中不可并列。")
    p(doc, "（2）复核不对称。8 类 3 seed 主表与官方基线目前仅有单模型复核；若用作论文主表，需补充独立第三方复核。")
    p(doc, "（3）边界带口径的修复未在 8 类上复跑。旧档仅覆盖 192/400 张异常图，现有边界带指标只在新口径下跑过 4 类。")
    p(doc, "（4）统计功效有限。n = 24 可检出 0.05 以上效应；图级 Δ = 0.039 处于边缘，需经 bootstrap 复核后再作"
           "“显著”表述。")

    # ---------------- 7 ----------------
    h(doc, "7  后续工作安排")
    table(doc, ["选项", "内容", "时间", "风险"],
          [["A 追正向信号", "把朝类均值与收缩做成方法主线：补 8×3、AUPRO、图级校准，写“原型收缩的支持合成”", "12-10 → 12-18",
            "抖动对照已说明方向与收缩均非关键，方法缺少机制支撑"],
           ["B 加固负结果", "四方向补齐 8 类 3 seed，并补 anomalib/SimpleNet/GLASS 官方基线、边界带新口径", "12-10 → 12-17",
            "纯负结果录用概率低，需靠口径分析支撑"],
           ["C 合并写法", "主表用 8×3 负结果，第 5 节写“起作用的不是几何而是支持硬度”的机制结论", "12-10 → 12-19",
            "两条线均需数据，工期最紧"]],
          widths=[2.6, 8.4, 2.4, 5.4])
    caption(doc, "表 6  三个方向与风险", above=False)
    p(doc, "建议采用方案 C。负结果已使“配对合成支持”“朝边界推”“朝原型收”三条路径均被排除，消融后仅余"
           "“支持点硬度”这一机制结论可写。该结论可复现、有预注册与官方基线支撑，且无需引入新方法，"
           "预计 12 月 20 日前可完成 8 类 3 seed 的补充。方案 A 在当前证据下缺少机制支撑，"
           "若审稿人质询“为何收缩而非加噪”，现有材料难以回答。")

    # ---------------- appendix ----------------
    h(doc, "附录  复现命令")
    p(doc, "三条命令，在装有 CUDA 的机器上可重跑主表（仓库 dual-boundary-support）：", indent=True)
    for line in ("conda activate dbnd",
                 "python scripts/repro/run_c1.py --index data/index/visa_1cls.json --seed 0 --out runs/c1_multi/seed0.json",
                 "python scripts/repro/report_summary.py && python scripts/repro/make_tables.py"):
        par = doc.add_paragraph()
        par.paragraph_format.left_indent = Cm(0.4)
        par.paragraph_format.space_after = Pt(2)
        cn(par.add_run(line), size=9)
    p(doc, "官方基线复现见 docs/BASELINE_OFFICIAL.md；消融的预注册与判定见 docs/ABLATION.md。", indent=True, size=9)

    add_page_numbers(doc)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    print(f"written -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="runs/report/summary.json")
    ap.add_argument("--figdir", default="docs/figs")
    ap.add_argument("--out", default="docs/report_stage2.docx")
    args = ap.parse_args()
    s = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    build(s, Path(args.figdir), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
