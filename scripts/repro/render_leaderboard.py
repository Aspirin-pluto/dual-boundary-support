"""Render docs/leaderboard.csv into a readable table plus a gap report.

    python scripts/repro/render_leaderboard.py --csv docs/leaderboard.csv --md docs/LEADERBOARD.md

Only stdlib on purpose: this must run on any machine that has python and the
CSV, not just the one with torch installed.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

DATASETS = [
    ("mvtec", "MVTec-AD"),
    ("visa", "VisA"),
    ("btad", "BTAD"),
    ("mpdd", "MPDD"),
]
METRICS = [("i_auroc", "I-AUROC"), ("p_auroc", "P-AUROC"), ("aupro", "AUPRO")]
TRACKS = [
    ("full", "全监督/无监督（用该类全部正常图训练，逐类训练）"),
    ("mc", "多类单模型（一个模型覆盖全部类别）"),
    ("few", "少样本 few-shot"),
    ("1shot", "单样本 1-shot"),
    ("zero", "零样本 zero-shot"),
]


def _f(cell: str):
    cell = (cell or "").strip()
    if not cell:
        return None
    try:
        return float(cell)
    except ValueError:
        return None


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("method") or "").strip()]
    for r in rows:
        for k in r:
            if isinstance(r[k], str):
                r[k] = r[k].strip()
    return rows


def _sort_key(r: dict):
    v = _f(r.get("mvtec_i_auroc"))
    shot = _f(r.get("shot"))
    return (-v if v is not None else 1e9, shot if shot is not None else 1e9, r["method"].lower())


def render(rows: list[dict]) -> str:
    out = []
    out.append("# Image anomaly detection leaderboard\n")
    out.append("Numbers are the *official* ones reported by each paper (see `source_url` / `source_locator` in")
    out.append("`docs/leaderboard.csv`). Empty cell = the paper does not report that dataset/metric; it is never")
    out.append("imputed. Our own row is marked `(ours)`.\n")

    for track, label in TRACKS:
        sub = sorted([r for r in rows if r.get("track") == track], key=_sort_key)
        if not sub:
            continue
        out.append(f"\n## {label}\n")
        head = ["method", "venue", "shot", "backbone"] + [f"{dn} {mn}" for _, dn in DATASETS for _, mn in METRICS[:2]]
        out.append("| " + " | ".join(head) + " |")
        out.append("|" + "|".join(["---"] * len(head)) + "|")
        for r in sub:
            cells = [r["method"], f'{r.get("venue","")} {r.get("year","")}', r.get("shot", ""), r.get("backbone", "")]
            for dk, _ in DATASETS:
                for mk, _ in METRICS[:2]:
                    cells.append(r.get(f"{dk}_{mk}") or "")
            out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def coverage(rows: list[dict]) -> str:
    """How many rows report each dataset/metric - exposes the holes in the table."""
    lines = ["## 覆盖度（有多少行真的报告了这个指标）\n"]
    lines.append("| dataset | metric | 报告行数 | 占比 |")
    lines.append("|---|---|---|---|")
    for dk, dn in DATASETS:
        for mk, mn in METRICS:
            n = sum(1 for r in rows if _f(r.get(f"{dk}_{mk}")) is not None)
            if n == 0:
                continue
            lines.append(f"| {dn} | {mn} | {n} | {100.0*n/len(rows):.0f}% |")
    return "\n".join(lines) + "\n"


def gap_report(rows: list[dict], ours: dict | None = None) -> str:
    """How many published methods would we beat on each metric/dataset."""
    lines = ["## 与靶子的差距\n"]
    if ours is None:
        ours = next((r for r in rows if "ours" in r["method"].lower()), None)
    if ours is None:
        return "\n".join(lines) + "（表里还没有我们自己的行，先占位再说差距。）\n"

    lines.append("| dataset | metric | ours | 表中报告该指标的 n | 被我们超过 | 占比 |")
    lines.append("|---|---|---|---|---|---|")
    for dk, dn in DATASETS:
        for mk, mn in METRICS:
            mine = _f(ours.get(f"{dk}_{mk}"))
            vals = [(_f(r.get(f"{dk}_{mk}")), r["method"]) for r in rows if r is not ours]
            vals = [(v, m) for v, m in vals if v is not None]
            if mine is None or not vals:
                continue
            beaten = sum(1 for v, _ in vals if mine > v)
            lines.append(f"| {dn} | {mn} | {mine:.1f} | {len(vals)} | {beaten} | {100.0*beaten/len(vals):.0f}% |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="docs/leaderboard.csv")
    ap.add_argument("--md", default="docs/LEADERBOARD.md")
    a = ap.parse_args(argv)

    rows = load(Path(a.csv))
    text = render(rows) + "\n" + coverage(rows) + "\n" + gap_report(rows)
    Path(a.md).write_text(text, encoding="utf-8")
    print(f"rows={len(rows)} -> {a.md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
