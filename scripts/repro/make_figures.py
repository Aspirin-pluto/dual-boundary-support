"""Render the paper's two headline figures from `docs/results.csv`.

Deliberately dependency-free: the SVGs are written by hand, so `make figures`
works in the bare conda env (no matplotlib, no seaborn, no LaTeX). If the
numbers in `docs/results.csv` change, both figures change with them.

    docs/figures/fig1_support_geometry.svg   C1 four arms, two backbones
    docs/figures/fig2_contamination.svg      C2 dose-response curve

Usage
-----
    python scripts/repro/make_figures.py
    python scripts/repro/make_figures.py --stdout   # dump SVG to console
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "docs" / "results.csv"
FIG_DIR = ROOT / "docs" / "figures"

INK = "#1f2328"
MUTED = "#6b7280"
GRID = "#e5e7eb"
ACCENT = "#c2410c"
BARS = ["#c2410c", "#1d4ed8", "#047857", "#7c3aed"]


def read_rows() -> list[dict]:
    if not CSV.exists():
        raise SystemExit("docs/results.csv missing - run scripts/repro/make_tables.py first")
    with CSV.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def series(rows: list[dict], experiment: str, metric: str, variant: str | None = None) -> dict:
    """variant -> mean value (target == __mean__)."""
    out = {}
    for r in rows:
        if r["experiment"] != experiment or r["metric"] != metric:
            continue
        if r["target"] != "__mean__":
            continue
        if variant is not None and r["variant"] != variant:
            continue
        out.setdefault(r["variant"], float(r["value"]))
    return out


def esc(text: str) -> str:
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def bar_chart(groups: list[tuple[str, dict]], title: str, subtitle: str,
              ymax: float = 1.0) -> str:
    width, height = 760, 420
    left, right, top, bottom = 70, 30, 70, 90
    pw, ph = width - left - right, height - top - bottom
    arms = list(groups[0][1].keys())
    ng, na = len(groups), len(arms)
    slot = pw / ng
    bw = slot / (na + 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{left}" y="34" font-size="17" font-weight="600" fill="{INK}">{esc(title)}</text>',
        f'<text x="{left}" y="54" font-size="12" fill="{MUTED}">{esc(subtitle)}</text>',
    ]
    for i in range(6):
        v = ymax * i / 5
        y = top + ph - ph * i / 5
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" '
                     f'text-anchor="end">{v:.1f}</text>')
    for gi, (gname, vals) in enumerate(groups):
        x0 = left + gi * slot
        parts.append(f'<text x="{x0 + slot / 2:.1f}" y="{top + ph + 22}" font-size="12" '
                     f'fill="{INK}" text-anchor="middle">{esc(gname)}</text>')
        for ai, arm in enumerate(arms):
            v = vals.get(arm, 0.0)
            h = ph * v / ymax
            x = x0 + bw * (ai + 0.5)
            y = top + ph - h
            color = BARS[ai % len(BARS)]
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw * 0.78:.1f}" height="{h:.1f}" '
                         f'fill="{color}" rx="2"/>')
            parts.append(f'<text x="{x + bw * 0.39:.1f}" y="{y - 5:.1f}" font-size="10.5" '
                         f'fill="{INK}" text-anchor="middle">{v:.3f}</text>')
    lx = left
    for ai, arm in enumerate(arms):
        parts.append(f'<rect x="{lx}" y="{height - 34}" width="11" height="11" fill="{BARS[ai % len(BARS)]}" rx="2"/>')
        parts.append(f'<text x="{lx + 16}" y="{height - 24}" font-size="11.5" fill="{INK}">{esc(arm)}</text>')
        lx += 16 + 8.5 * len(arm) + 26
    parts.append("</svg>")
    return "\n".join(parts)


def line_chart(points: list[tuple[float, float]], title: str, subtitle: str,
               xlabel: str, ylabel: str) -> str:
    width, height = 700, 400
    left, right, top, bottom = 70, 30, 70, 80
    pw, ph = width - left - right, height - top - bottom
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    xmin, xmax = 0.0, max(xs) if max(xs) else 1.0
    ymin = min(ys + [0.5]) if ys else 0.0
    ymax = max(ys + [0.6])
    pad = max(0.01, (ymax - ymin) * 0.25)
    ymin, ymax = ymin - pad, ymax + pad

    def X(v):
        return left + (pw * (v - xmin) / (xmax - xmin or 1))

    def Y(v):
        return top + ph - ph * (v - ymin) / (ymax - ymin or 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Helvetica, Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{left}" y="34" font-size="17" font-weight="600" fill="{INK}">{esc(title)}</text>',
        f'<text x="{left}" y="54" font-size="12" fill="{MUTED}">{esc(subtitle)}</text>',
    ]
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        y = Y(v)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="{MUTED}" '
                     f'text-anchor="end">{v:.3f}</text>')
    path = " ".join(("M" if i == 0 else "L") + f"{X(x):.1f},{Y(y):.1f}" for i, (x, y) in enumerate(points))
    parts.append(f'<path d="{path}" fill="none" stroke="{ACCENT}" stroke-width="2.4"/>')
    for x, y in points:
        parts.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="4" fill="{ACCENT}"/>')
        parts.append(f'<text x="{X(x):.1f}" y="{Y(y) - 10:.1f}" font-size="10.5" fill="{INK}" '
                     f'text-anchor="middle">{y:.3f}</text>')
        parts.append(f'<text x="{X(x):.1f}" y="{top + ph + 20}" font-size="11" fill="{MUTED}" '
                     f'text-anchor="middle">{x:.0f}%</text>')
    parts.append(f'<text x="{left + pw / 2:.1f}" y="{height - 20}" font-size="12" fill="{INK}" '
                 f'text-anchor="middle">{esc(xlabel)}</text>')
    parts.append(f'<text x="18" y="{top + ph / 2:.1f}" font-size="12" fill="{INK}" '
                 f'transform="rotate(-90 18 {top + ph / 2:.1f})" text-anchor="middle">{esc(ylabel)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stdout", action="store_true")
    args = ap.parse_args()
    rows = read_rows()

    s = series(rows, "c1_vits", "pixel_auroc")
    b = series(rows, "c1_vitb", "pixel_auroc")
    fig1 = bar_chart(
        [("ViT-S/14 (384d)", s), ("ViT-B/14 (768d)", b)],
        "Synthesized supports lose to direct anchors, and lose more with capacity",
        "C1, pixel AUROC averaged over 4 VisA classes; 1-shot; every arm gets 2316 supports",
        ymax=1.0,
    )

    c2_all = series(rows, "c2", "pixel_auroc")
    dose = []
    for k, v in c2_all.items():
        suffix = k[1:]
        if k.startswith("c") and suffix.isdigit():
            dose.append((float(suffix), v))
    dose.sort()
    fig2 = line_chart(
        dose if dose else [(0.0, 0.0)],
        "False-alarm contamination is a slow, monotone cost",
        "C2, pixel AUROC averaged over 4 classes; contamination = fraction of fake abnormal anchors injected",
        "injected false-alarm anchors (%)", "pixel AUROC",
    )

    if args.stdout:
        print(fig1)
        print(fig2)
        return 0
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    (FIG_DIR / "fig1_support_geometry.svg").write_text(fig1, encoding="utf-8")
    (FIG_DIR / "fig2_contamination.svg").write_text(fig2, encoding="utf-8")
    print(f"wrote {FIG_DIR.relative_to(ROOT)}/fig1_support_geometry.svg")
    print(f"wrote {FIG_DIR.relative_to(ROOT)}/fig2_contamination.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
