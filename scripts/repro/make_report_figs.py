"""Figures for the stage report (runs under the project env: needs matplotlib).

Usage:
    python scripts/repro/make_report_figs.py --summary runs/report/summary.json \
        --outdir runs/report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

C_MAIN, C_ALT, C_BAD = "#3f6fb5", "#8fb3e0", "#c0653c"


def bars_two_panel(per_arm, arms, labels, out, title):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=200)
    for ax, metric, name in zip(axes, ("pixel_auroc", "image_auroc"),
                                ("像素 AUROC", "图级 AUROC")):
        vals = [per_arm[metric]["per_arm"][a]["mean"] for a in arms]
        errs = [per_arm[metric]["per_arm"][a]["sd"] for a in arms]
        colors = [C_BAD if a in ("v5", "v5line075") else C_MAIN for a in arms]
        x = np.arange(len(arms))
        ax.bar(x, vals, yerr=errs, capsize=3, color=colors, width=0.62,
               error_kw={"lw": 0.9, "ecolor": "#444"})
        ax.set_xticks(x, labels, fontsize=8.5)
        ax.set_ylabel(name, fontsize=9)
        ax.set_ylim(0, 1.0)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.02, f"{v:.3f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default="runs/report/summary.json")
    ap.add_argument("--outdir", default="runs/report")
    args = ap.parse_args()
    s = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    c1 = s.get("c1")
    if c1:
        arms = [a for a in ("v7", "v5", "v5line", "v5shuffle") if a in c1["arms"]]
        labels = {"v7": "v7\n直接锚点", "v5": "v5\n配对合成",
                  "v5line": "v5line\n朝类均值", "v5shuffle": "v5shuffle\n打乱配对"}
        bars_two_panel(c1["metrics"], arms, [labels[a] for a in arms],
                       out / "fig1_c1.png",
                       "图 1  C1 四臂：8 类 × 3 seed 均值 ± 标准差")

    abl = s.get("abl")
    if abl:
        arms = [a for a in ("v7", "v5line", "v7shrink", "v5line015") if a in abl["arms"]]
        labels = {"v7": "v7", "v5line": "v5line\nα=0.45", "v7shrink": "v7shrink\n朝自身均值",
                  "v5line015": "v5line\nα=0.15"}
        bars_two_panel(abl["metrics"], arms, [labels[a] for a in arms],
                       out / "fig2_abl.png",
                       "图 2  方向 vs 收缩：同距离、同预算的对照")

    abl2 = s.get("abl2")
    if abl2:
        arms = [a for a in ("v7", "v7jitter", "v7shrink") if a in abl2["arms"]]
        labels = {"v7": "v7", "v7jitter": "v7+jitter\n等能量噪声", "v7shrink": "v7shrink\n朝自身均值"}
        bars_two_panel(abl2["metrics"], arms, [labels[a] for a in arms],
                       out / "fig3_jitter.png",
                       "图 3  抖动控制：等能量噪声是否也能带来增益")

    # baseline comparison
    base = s.get("baseline", {})
    pc = base.get("patchcore_1shot", {}).get("per_class", {})
    ours = base.get("ours_1shot", {}).get("per_class", {})
    common = [c for c in pc if c in ours]
    if common:
        fig, ax = plt.subplots(figsize=(9.2, 3.2), dpi=200)
        x = np.arange(len(common))
        w = 0.38
        ax.bar(x - w / 2, [pc[c]["image"] for c in common], w, label="官方 PatchCore（1-shot）", color=C_MAIN)
        ax.bar(x + w / 2, [ours[c]["image"] for c in common], w, label="本仓记忆读出（1-shot）", color=C_ALT)
        ax.set_xticks(x, common, fontsize=8.5)
        ax.set_ylabel("图级 AUROC", fontsize=9)
        ax.set_ylim(0.4, 1.02)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.6)
        ax.legend(fontsize=8, frameon=False)

        fig.tight_layout()
        fig.savefig(out / "fig4_baseline.png", bbox_inches="tight")
        plt.close(fig)

    print(f"figures -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

