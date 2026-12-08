"""Regenerate every number the paper cites, straight from `runs/**/*.json`.

Why this file exists: `runs/` is git-ignored (it is large and machine-specific),
so a reader who clones the repo cannot otherwise check a single number in the
manuscript. This script turns the run outputs into two tracked artifacts:

    docs/TABLES.md     human-readable tables, one section per experiment
    docs/results.csv   long format (experiment, variant, target, metric, value)

Both carry the generation date, the git commit, and a hash of every source JSON,
so any table row can be traced back to the exact run file that produced it.

Usage
-----
    python scripts/repro/make_tables.py                 # write docs/
    python scripts/repro/make_tables.py --check         # fail if docs/ is stale
    python scripts/repro/make_tables.py --stdout        # print only

No dependency beyond the standard library on purpose: CI runs it on every push.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_MD = ROOT / "docs" / "TABLES.md"
OUT_CSV = ROOT / "docs" / "results.csv"

# ---------------------------------------------------------------------------
# Experiment registry. Add a row here when a new experiment lands in runs/.
# ---------------------------------------------------------------------------
SPECS = [
    {
        "key": "c1_vits",
        "title": "C1 · four ways to build supports, matched budget (DINOv2 ViT-S/14)",
        "run": "runs/c1/c1_round1.json",
        "config": "configs/c1_vits.json",
        "arm": "arm",
        "metrics": ["supports", "pixel_auroc", "pixel_ap", "image_auroc"],
    },
    {
        "key": "c1_vitb",
        "title": "C1 · same protocol on ViT-B/14 (capacity control)",
        "run": "runs/c1_vitb/c1_vitb.json",
        "config": "configs/c1_vitb.json",
        "arm": "arm",
        "metrics": ["supports", "pixel_auroc", "pixel_ap", "image_auroc"],
    },
    {
        "key": "c1b",
        "title": "C1b · supports placed at the learned boundary f0 (1-shot)",
        "run": "runs/c1/c1b_round1.json",
        "config": "configs/c1b.json",
        "arm": "arm",
        "metrics": ["supports", "pixel_auroc", "pixel_ap", "image_auroc"],
    },
    {
        "key": "p1",
        "title": "P1 · does the abnormal side carry information the normal side does not?",
        "run": "runs/p1/p1_round1.json",
        "config": "configs/p1.json",
        "arm": "arm",
        "metrics": ["supports", "pixel_auroc", "pixel_ap", "image_auroc"],
    },
    {
        "key": "p1_dup",
        "title": "P1b · unique-anchor control (is the abnormal-side gain just repetition?)",
        "run": "runs/p1/p1_dup_control.json",
        "config": "configs/p1_dup.json",
        "arm": "arm",
        "metrics": ["supports", "pixel_auroc", "pixel_ap", "image_auroc"],
    },
    {
        "key": "p2",
        "title": "P2 · boundary-band metrics and the fusion vs memory readout",
        "run": "runs/p2/p2_metric.json",
        "config": "configs/p2.json",
        "arm": "arm",
        "metrics": ["pixel_auroc", "band_auroc", "band_ap", "image_auroc"],
    },
    {
        "key": "c2",
        "title": "C2 · false-alarm contamination dose-response",
        "run": "runs/c2/c2_contam.json",
        "config": "configs/c2.json",
        "arm": "arm",
        "metrics": ["supports", "pixel_auroc", "pixel_ap", "image_auroc"],
    },
    {
        "key": "v6",
        "title": "v6 · frozen inference-time support conditioning",
        "run": "runs/v6/v6.json",
        "config": "configs/v6.json",
        "arm": "arm",
        "metrics": ["pixel_auroc", "band_auroc", "image_auroc"],
    },
    {
        "key": "baseline_1shot",
        "title": "Baseline · 1-shot memory readout (K=1 normal image per class)",
        "run": "runs/base/fewshot_k1_shotonly.json",
        "config": "configs/baseline_1shot.json",
        "arm": "variant",
        "metrics": ["memory_patches", "pixel_auroc", "pixel_ap", "image_auroc"],
    },
]

# Headline contrasts the manuscript argues from: (label, variant A, variant B)
CONTRASTS = {
    "c1_vits": [("v7 − v5 (paired synthesis)", "v7", "v5")],
    "c1_vitb": [("v7 − v5 (paired synthesis)", "v7", "v5")],
    "c1b": [("v7(f0) − v5star", "v7", "v5star")],
}


# ---------------------------------------------------------------------------
def resolve_run(rel: str) -> Path | None:
    """`runs/` is git-ignored; `docs/runs/` is the frozen, tracked evidence copy."""
    for cand in (ROOT / rel, ROOT / "docs" / rel):
        if cand.exists():
            return cand
    return None


def load_rows(rel: str) -> list[dict]:
    path = resolve_run(rel)
    if path is None:
        raise SystemExit(f"missing run file: {rel} (looked in runs/ and docs/runs/)")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") or []
    if not isinstance(rows, list) or not rows:
        raise SystemExit(f"no rows in {rel}")
    return [r for r in rows if isinstance(r, dict)]


def short_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT, capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "working-tree"
    except Exception:  # pragma: no cover - git may be absent on some machines
        return "unknown"


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4f}"
    if v is None:
        return "—"
    return str(v)


def mean(rows: list[dict], key: str) -> float | None:
    vals = [float(r[key]) for r in rows if isinstance(r.get(key), (int, float))]
    if not vals:
        return None
    return sum(vals) / len(vals)


def targets_of(rows: list[dict]) -> list[str]:
    seen: list[str] = []
    for r in rows:
        t = r.get("target") or r.get("category")
        if t and t not in seen:
            seen.append(t)
    return seen


def arm_rows(rows: list[dict], arm_key: str, arm: str) -> list[dict]:
    return [r for r in rows if r.get(arm_key) == arm]


def unique(seq):
    out = []
    for x in seq:
        if x not in out:
            out.append(x)
    return out


# ---------------------------------------------------------------------------
def render_spec(spec: dict) -> tuple[str, list[list]]:
    rows = load_rows(spec["run"])
    arm_key = spec["arm"]
    metrics = spec["metrics"]
    arms = unique([r.get(arm_key) for r in rows if r.get(arm_key)])
    targets = targets_of(rows)

    lines = [f"### {spec['title']}", ""]
    lines.append(
        f"`{spec['run']}` · `{spec['config']}` · "
        f"{len(rows)} rows · arms: {', '.join(arms)} · targets: {', '.join(targets)}"
    )
    lines.append("")
    header = [arm_key, "target"] + metrics
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    csv_rows = []
    for arm in arms:
        sub = arm_rows(rows, arm_key, arm)
        for r in sub:
            cells = [arm, r.get("target") or r.get("category", "—")] + [fmt(r.get(m)) for m in metrics]
            lines.append("| " + " | ".join(cells) + " |")
            for m in metrics:
                if isinstance(r.get(m), (int, float)):
                    csv_rows.append([spec["key"], spec["run"], arm,
                                     r.get("target") or r.get("category", ""), m, r[m]])
        means = [mean(sub, m) for m in metrics]
        cells = [f"**{arm}**", f"**mean({len(sub)})**"] + [f"**{fmt(v)}**" for v in means]
        lines.append("| " + " | ".join(cells) + " |")
        for m, v in zip(metrics, means):
            if v is not None:
                csv_rows.append([spec["key"], spec["run"], arm, "__mean__", m, round(v, 6)])
    lines.append("")

    for label, a, b in CONTRASTS.get(spec["key"], []):
        ra, rb = arm_rows(rows, arm_key, a), arm_rows(rows, arm_key, b)
        if not ra or not rb:
            continue
        lines.append(f"**Contrast — {label}** (mean over {len(ra)} targets)")
        lines.append("")
        lines.append("| metric | " + a + " | " + b + " | Δ (A−B) | per-class Δ |")
        lines.append("|---|---|---|---|---|")
        for m in metrics:
            if m == "supports":
                continue
            ma, mb = mean(ra, m), mean(rb, m)
            if ma is None or mb is None:
                continue
            per_class = []
            for t in targets:
                va = [r.get(m) for r in ra if r.get("target") == t]
                vb = [r.get(m) for r in rb if r.get("target") == t]
                if va and vb and isinstance(va[0], (int, float)) and isinstance(vb[0], (int, float)):
                    per_class.append(f"{t} {va[0] - vb[0]:+.4f}")
            lines.append(f"| {m} | {fmt(ma)} | {fmt(mb)} | {ma - mb:+.4f} | "
                         + ", ".join(per_class) + " |")
            csv_rows.append([spec["key"], spec["run"], f"{a}-{b}", "__mean__", f"delta_{m}",
                             round(ma - mb, 6)])
        lines.append("")
    return "\n".join(lines), csv_rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="exit 1 if docs/ is stale")
    ap.add_argument("--stdout", action="store_true", help="print instead of writing")
    args = ap.parse_args()

    commit = git_commit()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    head = [
        "# Tables (generated)",
        "",
        f"Generated **{stamp}** at commit `{commit}` by `scripts/repro/make_tables.py`.",
        "Do not edit by hand: re-run the script instead. Machine-readable copy: "
        "[`results.csv`](results.csv).",
        "",
        "Source files (sha256 of every JSON the tables below are built from):",
        "",
    ]
    for spec in SPECS:
        p = resolve_run(spec["run"])
        if p is not None:
            head.append(f"- `{p.relative_to(ROOT).as_posix()}` · `{short_hash(p)}`")
    head.append("")

    body, csv_rows = [], []
    for spec in SPECS:
        text, rows = render_spec(spec)
        body.append(text)
        csv_rows.extend(rows)
    doc = "\n".join(head) + "\n" + "\n".join(body)

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["experiment", "run_file", "variant", "target", "metric", "value"])
    for row in csv_rows:
        writer.writerow(row)
    csv_text = buf.getvalue()

    if args.stdout:
        sys.stdout.write(doc)
        sys.stdout.write("\n\n--- results.csv ---\n")
        sys.stdout.write(csv_text)
        return 0

    stale = False
    for path, text in ((OUT_MD, doc), (OUT_CSV, csv_text)):
        old = path.read_text(encoding="utf-8") if path.exists() else ""
        # The timestamp changes every run; compare everything else.
        norm = lambda s: "\n".join(l for l in s.splitlines() if not l.startswith("Generated **"))
        if norm(old) != norm(text):
            stale = True
            if args.check:
                print(f"STALE: {path.relative_to(ROOT)}")
        if not args.check:
            with path.open("w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            print(f"wrote {path.relative_to(ROOT)}")
    if args.check:
        return 1 if stale else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
