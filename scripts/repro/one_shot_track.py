"""Render the 1-shot / zero-shot slice of the leaderboard as its own target sheet.

    python scripts/repro/one_shot_track.py --csv docs/leaderboard.csv --out docs/ONE_SHOT_TRACK.md
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import statistics as st

TRACKS = {"1shot", "few", "zero", "0shot", "zeroshot", "fewshot"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="docs/leaderboard.csv")
    ap.add_argument("--out", default="docs/ONE_SHOT_TRACK.md")
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(pathlib.Path(a.csv).open(encoding="utf-8"))]
    sel = [r for r in rows if r["track"].strip().lower() in TRACKS]

    def val(r, k):
        try:
            return float(r[k])
        except (KeyError, TypeError, ValueError):
            return None

    def pct(xs, q):
        xs = sorted(xs)
        if not xs:
            return None
        i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
        return xs[i]

    out = ["# 1-shot / zero-shot target sheet", "",
           "Slice of `docs/leaderboard.csv` restricted to few-shot and zero-shot tracks; full-shot",
           "rows are excluded because they train on the whole normal set and are not a fair target.",
           ""]
    head = "| method | venue | year | track | backbone | shot | MVTec I | MVTec P | VisA I | VisA P | verified |"
    out += [head, "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(sel, key=lambda r: -(val(r, "mvtec_i_auroc") or -1)):
        out.append("| {method} | {venue} | {year} | {track} | {backbone} | {shot} | {mi} | {mp} | {vi} | {vp} | {ver} |".format(
            method=r["method"], venue=r["venue"], year=r["year"], track=r["track"],
            backbone=r["backbone"] or "?", shot=r["shot"] or "?",
            mi=r["mvtec_i_auroc"] or "—", mp=r["mvtec_p_auroc"] or "—",
            vi=r["visa_i_auroc"] or "—", vp=r["visa_p_auroc"] or "—", ver=r["verified"]))

    mi = [val(r, "mvtec_i_auroc") for r in sel if val(r, "mvtec_i_auroc") is not None]
    vi = [val(r, "visa_i_auroc") for r in sel if val(r, "visa_i_auroc") is not None]
    vis_line = (f"- VisA image AUROC: best {max(vi):.3f}, 70th percentile **{pct(vi, 0.7):.3f}**, "
                f"median {st.median(vi):.3f}") if vi else "- VisA image AUROC: no row in this slice reports it"
    out += ["", "## Target lines", "",
            f"- rows on the 1-shot / zero-shot track: **{len(sel)}**",
            f"- MVTec image AUROC: best {max(mi):.3f}, 70th percentile **{pct(mi, 0.7):.3f}**, median {st.median(mi):.3f}",
            vis_line,
            "", "## Where our rows sit", "",
            "| row | MVTec I | gap to 70th pct | source |",
            "|---|---|---|---|"]
    for r in rows:
        if r["venue"] == "ours":
            v = val(r, "mvtec_i_auroc")
            gap = (v - pct(mi, 0.7)) if v is not None else None
            out.append(f"| {r['method']} | {r['mvtec_i_auroc'] or '—'} | {gap:+.3f} | {r['source_url']} |" if gap is not None
                       else f"| {r['method']} | — | — | {r['source_url']} |")
    out += ["", "Our rows are 1-shot, 448 px, DINOv2 ViT-S/14; papers above 96 often use ViT-L @ 672 px,",
            "which does not fit an 8 GB card. The gap is therefore reported together with the backbone."]
    pathlib.Path(a.out).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"rows={len(sel)} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
