"""Render the paper-facing tables (markdown + LaTeX) from recorded artefacts.

Inputs (all already verified elsewhere, this script never invents a number):
    docs/leaderboard.csv                     41-row traceable leaderboard
    runs/baselines/subspacead_1shot_res448*.csv  official-pipeline ablations

Outputs:
    docs/tables/t1_oneshot.{md,tex}  1-shot track, opponents only
    docs/tables/t2_ablation.{md,tex} layer band / augmentation ablation
    docs/tables/t3_ours.{md,tex}     our rows, both tracks

Usage: python scripts/repro/make_paper_tables.py [--outdir docs/tables]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
COLS = ["mvtec_i_auroc", "mvtec_p_auroc", "mvtec_aupro", "visa_i_auroc", "visa_p_auroc",
        "btad_i_auroc", "btad_p_auroc", "btad_aupro", "mpdd_i_auroc", "mpdd_p_auroc"]


def f(v: str, digits: int = 1) -> str:
    """Accept either 0.9703 (fraction) or 97.03 (percent); blank stays blank."""
    if not v:
        return "--"
    x = float(v)
    if x > 1.5:          # leaderboard stores percentages
        return f"{x:.{digits}f}"
    return f"{x * 100:.{digits}f}"


def load_rows() -> list[dict]:
    return list(csv.DictReader((ROOT / "docs" / "leaderboard.csv").open(encoding="utf-8")))


def read_avg(path: Path) -> dict:
    rows = list(csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines()))
    avg = rows[-1]
    return {"name": path.stem, "n": len(rows) - 1,
            "image": float(avg["Image AUROC"]), "pixel": float(avg["Pixel AUROC"]),
            "aupro": float(avg["AU-PRO"]) if avg.get("AU-PRO") else float("nan")}


def find_csv(pattern: str) -> Path | None:
    hits = sorted(glob.glob(str(ROOT / "runs" / "baselines" / pattern)))
    return Path(hits[-1]) if hits else None


def md_table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def tex_table(caption: str, label: str, header: list[str], rows: list[list[str]],
              width: str = r"\linewidth") -> str:
    spec = "l" + "r" * (len(header) - 1)
    body = ["\\toprule", " & ".join(header) + r" \\", "\\midrule"]
    body += [" & ".join(r) + r" \\" for r in rows]
    body += ["\\bottomrule"]
    return ("\\begin{table*}[t]\n\\centering\n\\caption{%s}\n\\label{%s}\n"
            "\\resizebox{%s}{!}{%%\n\\begin{tabular}{%s}\n%s\n\\end{tabular}}\n\\end{table*}\n"
            % (caption, label, width, spec, "\n".join(body)))


def t1_oneshot(rows: list[dict]) -> tuple[str, str]:
    sel = [r for r in rows if r["shot"] == "1" and not r["method"].lower().startswith("ours")]
    sel.sort(key=lambda r: -(float(r["mvtec_i_auroc"]) if r["mvtec_i_auroc"] else -1))
    head = ["Method", "Venue", "Backbone", "MVTec I", "MVTec P", "MVTec AU-PRO",
            "VisA I", "VisA P", "BTAD I", "MPDD I", "Src"]
    body = [[r["method"], r["venue"], r["backbone"].split("/")[0][:18],
             f(r["mvtec_i_auroc"]), f(r["mvtec_p_auroc"]), f(r["mvtec_aupro"]),
             f(r["visa_i_auroc"]), f(r["visa_p_auroc"]), f(r["btad_i_auroc"]),
             f(r["mpdd_i_auroc"]), "OK" if r["verified"] == "true" else "part"] for r in sel]
    return md_table(head, body), tex_table(
        "1-shot / few-shot track on the four standard benchmarks (image AUROC unless noted).",
        "tab:oneshot", head, body)


def t2_ablation() -> tuple[str, str]:
    runs = [("layers -1..-8, aug 7 (ref)", find_csv("*_b_l8_*.csv")),
            ("layers -1..-4, aug 7", find_csv("*_b_l4_*.csv")),
            ("layers -1..-12, aug 7", find_csv("*_b_l12_*.csv")),
            ("layers -1..-8, aug 0", find_csv("*_b_aug0_*.csv"))]
    base = read_avg(runs[0][1]) if runs[0][1] else None
    rows = []
    for name, path in runs:
        if not path:
            rows.append([name, "--", "--", "--", "--", "missing"])
            continue
        a = read_avg(path)
        d = f"{(a['image'] - base['image']) * 100:+.2f}" if base else "--"
        rows.append([name, f"{a['image'] * 100:.2f}", f"{a['pixel'] * 100:.2f}",
                     f"{a['aupro'] * 100:.2f}", d, f"{a['n']} cls"])
    head = ["Configuration", "Image AUROC", "Pixel AUROC", "AU-PRO", "dImage", "Scope"]
    return md_table(head, rows), tex_table(
        "Ablation of the official 1-shot pipeline on MVTec AD (15 classes, res 448).",
        "tab:ablation", head, rows)


def t3_ours(rows: list[dict]) -> tuple[str, str]:
    sel = [r for r in rows if r["method"].lower().startswith("ours")]
    head = ["Variant", "Track", "MVTec I", "MVTec P", "VisA I", "VisA P", "BTAD I", "Note"]
    body = [[r["method"], r["track"] + "/" + r["shot"], f(r["mvtec_i_auroc"]),
             f(r["mvtec_p_auroc"]), f(r["visa_i_auroc"]), f(r["visa_p_auroc"]),
             f(r["btad_i_auroc"]), r["note"][:60]] for r in sel]
    return md_table(head, body), tex_table("Our rows.", "tab:ours", head, body)


def t4_supports() -> tuple[str, str]:
    """Ours vs official at the *same* config (layers -1..-4, base, aug 7)."""
    src = ROOT / "runs" / "supp_aug" / "summary.json"
    if not src.exists():
        return "missing runs/supp_aug/summary.json\n", "% no data\n"
    d = json.loads(src.read_text(encoding="utf-8"))
    paired = d.get("paired", {})
    psrc = ROOT / "runs" / "supp_aug" / "paired_sign.json"
    sign = json.loads(psrc.read_text(encoding="utf-8")) if psrc.exists() else {}
    rows = []
    for arm in ("none", "shrink", "jitter"):
        a = d["arms"][arm]
        p = paired.get(arm, {})
        sig = sign.get(arm, {})
        ip = sig.get("Image AUROC", {})
        pp = sig.get("Pixel AUROC", {})
        rows.append([
            arm,
            f"{a['Image AUROC']:.2f}", f"{a['Pixel AUROC']:.2f}", f"{a['AU-PRO']:.2f}",
            f"{p.get('d_image', 0):+.2f}" if p else "--",
            f"{ip.get('better', '')}/{ip.get('worse', '')} (p={ip.get('p', '')})" if ip else "--",
            f"{pp.get('better', '')}/{pp.get('worse', '')} (p={pp.get('p', '')})" if pp else "--",
        ])
    head = ["Arm", "Image AUROC", "Pixel AUROC", "AU-PRO", "dImage vs none",
            "Image better/worse", "Pixel better/worse"]
    return md_table(head, rows), tex_table(
        "Support-point intervention on the official SubspaceAD pipeline "
        "(MVTec, 15 classes, k=1, DINOv2-base, layers -1..-4, aug 7). "
        "better/worse are classes out of 15; p is an exact two-sided sign test.",
        "tab:supports", head, rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="docs/tables")
    a = ap.parse_args()
    out = ROOT / a.outdir
    out.mkdir(parents=True, exist_ok=True)

    rows = load_rows()
    for stem, (md, tex) in {
        "t1_oneshot": t1_oneshot(rows),
        "t2_ablation": t2_ablation(),
        "t3_ours": t3_ours(rows),
        "t4_supports": t4_supports(),
    }.items():
        (out / f"{stem}.md").write_text(md + "\n", encoding="utf-8")
        (out / f"{stem}.tex").write_text(tex, encoding="utf-8")
        print(f"[ok] {stem}: {len(md.splitlines()) - 2} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

