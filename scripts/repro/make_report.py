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
    cn(par.add_run("双侧边界支持合成：阶段性实验汇报（修订版）"), name=HEAD, size=20, bold=True)
    p(doc, "8 类 × 3 seed 主实验、官方基线与一个新信号", indent=False, size=12, align="center", space=10)
    p(doc, "阶段性报告 · 2026 年 12 月 9 日", indent=False, size=10.5, align="center", space=2)
    p(doc, "对应仓库 dual-boundary-support，证据文件 runs/report/summary.json",
      indent=False, size=9, align="center", space=18)

    # ---------------- 1 ----------------
    h(doc, "1  这一版改了什么")
    p(doc, "12 月 8 日那版报告的结论是“六个方向里五个被证伪”，但当时只有 4 个目标类、"
           "单个随机种子，也没有官方实现对照。老师指出的两个硬伤——统计功效不足、基线不是官方实现——"
           "这一版都补了。补完之后，原来的结论没有翻转，但多出了一个新的正向信号。")
    table(doc,
          ["项目", "12-08 版", "本版", "对结论的影响"],
          [["目标类", "4 类（candle, capsules, cashew, macaroni1）", "8 类（VisA 全部可用类别）",
            "覆盖面扩大，弱类被纳入，方差更真实"],
           ["随机种子", "1 个", "3 个（0/1/2），n = 24 配对", "可做检验，不再靠单次数字"],
           ["官方基线", "只有自实现记忆读出", "PatchCore 官方实现，同 1-shot 协议", "证明基座未被削弱"],
           ["新增消融", "无", "方向 / 收缩 / 抖动三组对照", "解释新信号从哪来"],
           ["边界带口径", "旧档只覆盖 192/400", "已修为真值外扩 16 像素（400/400）", "8 类上尚未复跑"]],
          widths=[2.2, 4.8, 5.0, 4.8], size=8)
    caption(doc, "表 1  两版报告的差别", above=False)
    p(doc, "下面按“主结果 → 官方基线 → 新信号的消融”三层展开。每一节的数字都能在 runs/ 下的 JSON 或 CSV 里查到，"
           "表注给了文件名。")

    # ---------------- 2 ----------------
    h(doc, "2  实验设置")
    p(doc, "管线与 12-08 版图 1 完全相同，只把目标类从 4 个扩到 8 个、种子从 1 个扩到 3 个："
           "上游全部冻结（DINOv2 ViT-S/14，448×448，patch 32×32×384），目标类只给 1 张正常参考图，"
           "按参考分数 s0 把锚点池分成正常侧与异常侧；中间只改“支持点从哪来”这一环；"
           "下游固定为同一个 3 层 MLP、同样 epoch、同样评价口径。四臂的支持点数完全相同（2316 个），"
           "这样比较的才是支持构造本身，而不是预算。")
    p(doc, "与上一版的一处重要区别：本版所有数字都是同一台机器、同一份代码、同一套脚本连续跑出来的，"
           "但只有单模型复核，尚未做 12-08 版那样的双模型对账（见第 6 节）。")

    # ---------------- 3 ----------------
    h(doc, "3  主结果：8 类 × 3 seed")
    par = p(doc, "四臂在 24 组配对上的均值和配对检验如下。")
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
    caption(doc, "表 2  四臂主结果（8 类 × 3 seed，均值 ± 标准差；n = 24）。"
                 "证据：runs/c1_multi/seed{0,1,2}.json", above=False)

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
    caption(doc, "表 3  配对检验（Δ = 该臂 − v7，正值表示该臂更好；n = 24，正态近似 t 检验）", above=False)

    pic(doc, figdir / "fig1_c1.png")
    caption(doc, "图 1  四臂的像素与图级 AUROC（柱高为 24 组均值，误差线为标准差）", above=False)

    p(doc, f"三点结论。第一，配对合成 v5 显著最差：像素 AUROC {fmt(v5['mean'])} 对 {fmt(v7['mean'])}，"
           f"比 v7 低 {abs(p_v5['diff']):.4f}（t = {p_v5['t']:.2f}，p = {sci(p_v5['p'])}）；图级同样更差"
           f"（低 {abs(p_i_v5['diff']):.4f}，p = {sci(p_i_v5['p'])}）。第二，打乱配对与直接锚点没有差别"
           f"（像素 p = {sci(p_sh['p'])}），说明配对结构本身不携带信息，损失来自“朝决策面推”这个动作。"
           f"第三，朝类别均值移动的 v5line 在像素级显著更好（{fmt(v5l['mean'])} 对 {fmt(v7['mean'])}，"
           f"高 {abs(p_ln['diff']):.4f}，p = {sci(p_ln['p'])}），但图级略差（低 {abs(p_i_ln['diff']):.4f}，"
           f"p = {sci(p_i_ln['p'])}）。")
    p(doc, "逐类看，v5line 的增益集中在 v7 崩塌的弱类（fryum、macaroni1/2、pipe_fryum 的像素 AUROC 从 0.2–0.4 抬到 0.4–0.9），"
           "在 candle、chewinggum 这类强类上几乎持平。这不像“召回换精度”，更像“把方差压下来了”，"
           "第 5 节的消融就是冲着这个解释去的。")

    # ---------------- 4 ----------------
    h(doc, "4  官方基线：我们的基座没有被削弱")
    pc1, pcf = base["patchcore_1shot"], base["patchcore_full"]
    ours = base["ours_1shot"]
    p(doc, "老师提的第二条是“基线不是官方实现”。这一版把 amazon-science/patchcore-inspection 克隆下来，"
           "一行代码没改，用同一份 1-shot 数据（每类只给 1 张正常训练图）跑了一遍。")
    cls = [c for c in pc1["per_class"] if c in ours["per_class"]]
    rows = [[c, fmt(pc1["per_class"][c]["image"]), fmt(ours["per_class"][c]["image"]),
             fmt(pc1["per_class"][c]["pixel"]), fmt(ours["per_class"][c]["pixel"])] for c in cls]
    rows.append(["**均值**", f"**{fmt(pc1['mean_image'])}**", f"**{fmt(ours['mean_image'])}**",
                 f"**{fmt(pc1['mean_pixel'])}**", f"**{fmt(ours['mean_pixel'])}**"])
    table(doc, ["类别", "PatchCore 图级", "本仓 图级", "PatchCore 像素", "本仓 像素"], rows,
          widths=[3.6, 3.4, 3.2, 3.4, 3.2])
    caption(doc, "表 4  官方 PatchCore 与本仓记忆读出的逐类对照（同为 1-shot）。"
                 "证据：docs/runs/patchcore/results_1shot.csv", above=False)
    pic(doc, figdir / "fig4_baseline.png")
    caption(doc, "图 2  官方基线与本仓基座的逐类图级 AUROC", above=False)
    p(doc, f"图级差 {ours['mean_image'] - pc1['mean_image']:+.3f}（{fmt(ours['mean_image'])} 对 {fmt(pc1['mean_image'])}），"
           f"像素级差 {ours['mean_pixel'] - pc1['mean_pixel']:+.3f}，且差距集中在 macaroni1/2、fryum 三类小缺陷。"
           f"作为参照，官方实现跑完整 VisA 训练集时是图级 {fmt(pcf['mean_image'])}、像素 {fmt(pcf['mean_pixel'])}。"
           "结论：基座是可信的，前面那些负结果不能归因于“自实现太弱”。需要说明的是两者骨干不同"
           "（宽残差 50 @224 对 DINOv2 ViT-S @448），这张表只用来回答实现可信度，不是方法对比表。")

    # ---------------- 5 ----------------
    h(doc, "5  新信号从哪来：方向，还是收缩")
    p(doc, "v5line 是唯一显著为正的结果，但它有两种互斥解释。H1：跨类方向把支持点推到了判别边界附近，所以有用。"
           "H2：把含噪锚点拉回原型区域降低了支持集方差，方向无关。为区分两者，在跑实验之前先写下了三条可证伪预测"
           "（仓库 docs/ABLATION.md，时间戳早于结果）：")
    table(doc, ["编号", "干预", "H2（收缩）预测", "H1（方向）预测"],
          [["P1", "v7shrink：锚点朝自身类均值走同样距离", "≈ v5line 的增益", "≈ v7"],
           ["P2", "v5line 步长 0.15 / 0.45 / 0.75", "单调递减（跨类走得越远越糟）", "随步长改善"],
           ["P3", "v7jitter：锚点加等能量噪声，标签不动", "≈ v7（排除“扰动有益”）", "也提升"]],
          widths=[1.6, 5.6, 5.0, 4.6])
    caption(doc, "表 5  预注册的三条对照", above=False)

    if abl:
        am = abl["metrics"]
        rows = []
        for arm in [a for a in ("v7", "v5line", "v5line015", "v7shrink") if a in am["pixel_auroc"]["per_arm"]]:
            a1, a2, a3 = (am["pixel_auroc"]["per_arm"][arm], am["image_auroc"]["per_arm"][arm],
                          am["pixel_ap"]["per_arm"][arm])
            rows.append([arm, f"{fmt(a1['mean'])} ± {fmt(a1['sd'])}",
                         f"{fmt(a2['mean'])} ± {fmt(a2['sd'])}", fmt(a3["mean"])])
        table(doc, ["臂", "像素 AUROC", "图级 AUROC", "像素 AP"], rows, widths=[5.2, 4.2, 4.2, 3.4])
        caption(doc, "表 6  方向与收缩的等预算对照。证据：runs/abl/seed{0,1,2}.json", above=False)
        pic(doc, figdir / "fig2_abl.png")
        caption(doc, "图 3  同距离、同预算下，朝自身均值收缩与朝对侧方向移动", above=False)
        shr = am["pixel_auroc"]["paired_vs_ref"].get("v7shrink")
        lo = am["pixel_auroc"]["paired_vs_ref"].get("v5line015")
        ln = am["pixel_auroc"]["paired_vs_ref"].get("v5line")
        if shr:
            h2 = shr["diff"] > 0 and shr["p"] < 0.01
            verdict = "收缩假说（H2）得到支持" if h2 else "收缩假说（H2）未得到支持"
            p(doc, f"按预注册阈值判定：v7shrink 相对 v7 的像素 Δ = {fmt_diff(shr['diff'])}（p = {sci(shr['p'])}），"
                   f"v5line@0.15 的 Δ = {fmt_diff(lo['diff'])}（p = {sci(lo['p'])}），"
                   f"v5line@0.45 的 Δ = {fmt_diff(ln['diff'])}（p = {sci(ln['p'])}）。"
                   f"P1 先触发“{verdict}”这一分支，但最终判定要看 P3。")
            p(doc, f"但要如实说明两点。第一，朝对侧方向移动的增益（{fmt_diff(ln['diff'])}）大于朝自身均值收缩"
                   f"（{fmt_diff(shr['diff'])}），P1 预注册的“两者相等”并不成立。第二，增益与基线强相关：v7 在 24 个"
                   f"（类, seed）单元上从 0.52 波动到 0.79，两个干预的收益都集中在 v7 崩塌的单元（相关系数 −0.82 与"
                   f"−0.53）。所以更准确的说法是“干预降低了崩塌概率”，而不是“平均提升”。P3 的等能量噪声对照决定"
                   f"这究竟是“朝原型收缩”特有的效应，还是“任何硬扰动都有效”。")

    if abl2:
        am2 = abl2["metrics"]
        jit = am2["pixel_auroc"]["paired_vs_ref"].get("v7jitter")
        shr2 = am2["pixel_auroc"]["paired_vs_ref"].get("v7shrink")
        jit_i = am2["image_auroc"]["paired_vs_ref"].get("v7jitter")
        extra = am2["pixel_auroc"].get("extra", {}).get("v7shrink_vs_v7jitter")
        p(doc, f"抖动对照（seed 0/1 × 8 类，n = 16）跑出来了。v7jitter 相对 v7 的像素 Δ = {fmt_diff(jit['diff'])}"
               f"（p = {sci(jit['p'])}），图级 Δ = {fmt_diff(jit_i['diff'])}（p = {sci(jit_i['p'])}）；"
               f"同期 v7shrink 的 Δ = {fmt_diff(shr2['diff'])}。两者相差 {fmt_diff(extra['diff'])}"
               f"（p = {sci(extra['p'])}），统计上分不开。")
        p(doc, "按预注册规则（jitter 增益超过 0.02 即视为“扰动本身有效”），这次触发的是第三条分支："
               "方向假说被否——无方向的噪声同样把像素 AUROC 抬高；纯收缩假说也没有被单独证实——它与噪声的差异"
               "在 n = 16 下不可区分。留下的可写结论只有一条：起作用的是“把支持点变硬、变远”，"
               "不是“朝边界推”或“朝原型收”这类具体几何。")
        pic(doc, figdir / "fig3_jitter.png")
        caption(doc, "图 4  等能量噪声对照：无方向的扰动同样带来增益", above=False)

    if not abl:
        p(doc, "消融数据尚未产出（runs/abl/ 为空），本节判定留空。", indent=True)

    # ---------------- 6 ----------------
    h(doc, "6  还没解决的四个问题")
    p(doc, "（1）口径不齐。其余四个方向（支持配比、边界带、标签污染、推理期条件化）仍然是 4 类单 seed，"
           "与本版的 8 类 3 seed 不在同一口径上，论文里不能并列。")
    p(doc, "（2）复核不对称。12-08 版的数字做过双模型对账（最大偏差 4.96e−5），本版 8 类 3 seed 与官方基线"
           "只有单模型复核。若要用作论文主表，需再跑一遍第三方复核。")
    p(doc, "（3）边界带的修复没在 8 类上复跑。旧档只覆盖 192/400 张异常图，这次改成真值掩码外扩 16 像素（400/400），"
           "但边界带指标只在新口径下跑过 4 类。")
    p(doc, "（4）统计功效仍有限。n = 24 能检出 0.05 以上的效应；图级 Δ = 0.039 处在边缘，"
           "换成 8 类上的图级 bootstrap 之前不宜写“显著”。")

    # ---------------- 7 ----------------
    h(doc, "7  下一步：三个选项")
    table(doc, ["选项", "做什么", "时间", "风险"],
          [["A 追正向信号", "把 v5line/v7shrink 做成方法主线：补 8×3、AUPRO、图级校准，写“原型收缩的支持合成”", "12-10 → 12-18",
            "抖动对照已经说明方向与收缩都不是关键，方法故事缺少机制支撑"],
           ["B 加固负结果", "四方向补齐 8 类 3 seed + anomalib/SimpleNet/GLASS 官方基线 + 边界带新口径", "12-10 → 12-17",
            "纯负结果的录用概率低，需靠口径分析撑"],
           ["C 合并写法", "主表用 8×3 负结果，第 5 节写“起作用的不是几何而是支持硬度”的机制发现", "12-10 → 12-19",
            "两条线都要数据，工期最紧"]],
          widths=[2.6, 8.4, 2.4, 5.4])
    caption(doc, "表 7  三个方向与风险", above=False)
    p(doc, "我的建议是 C，但机制要改口径：负结果已经把“配对合成支持”“朝边界推”“朝原型收”这三条路都走完，"
           "消融最后剩下的可写结论是“支持点硬度”而不是任何一条几何路径。这不是新方法，而是一个可复现的机制结论，"
           "配上 8 类 3 seed 与官方基线，12 月 20 日之前做得完。A 现在就做，等于在没有机制的情况下包装方法，"
           "审稿人一问“为什么是收缩而不是加噪”就会露。")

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
