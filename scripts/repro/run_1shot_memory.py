"""1-shot memory readout: no training, no anomalous image, no source class.

Baseline row for the leaderboard and the floor every support arm has to beat.
Memory = k nearest patches of the single normal reference image; the score map is
the patch distance to that memory, upsampled to pixels.

    python scripts/repro/run_1shot_memory.py --index data/index/mvtec.json --seed 0
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.backbone import extract, grid_for, load_mask, load_model, memory_from, score_maps  # noqa: E402
from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402


def _safe(v):
    v = float(v)
    return v if np.isfinite(v) else float("nan")


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--targets", default="")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--coreset", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    recs = load_index(a.index)
    cats = [c.strip() for c in a.targets.split(",")] if a.targets else \
        sorted({r["category"] for r in recs})
    model = load_model(a.model, a.resolution)

    rows = []
    for cat in cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train"
                 and r["label"] == 0][: a.shot]
        t0 = time.time()
        mem = memory_from(model, [r["path"] for r in shots], a.resolution, a.coreset, a.seed)
        maps = score_maps(model, [r["path"] for r in test], a.resolution, mem)
        masks = np.stack([load_mask(r["mask"], a.resolution) for r in test])
        labels = np.array([r["label"] for r in test])
        y_pix = masks.reshape(-1).astype(bool)
        s_pix = maps.reshape(-1)
        img = maps.reshape(maps.shape[0], -1).max(1).values if hasattr(maps, "reshape") else None
        row = {"target": cat, "memory": int(mem.shape[0]),
               "pixel_auroc": round(_safe(roc_auc(y_pix, s_pix)), 4),
               "pixel_ap": round(_safe(average_precision(y_pix, s_pix)), 4),
               "image_auroc": round(_safe(roc_auc(labels, img)), 4),
               "test_images": int(len(labels))}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), f"({time.time()-t0:.0f}s)")

    m_px = float(np.nanmean([r["pixel_auroc"] for r in rows]))
    m_img = float(np.nanmean([r["image_auroc"] for r in rows]))
    print(f"\nmean pixel AUC {m_px:.4f} | mean image AUC {m_img:.4f} | classes {len(rows)}")

    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(a), "rows": rows,
                                 "mean_pixel_auroc": round(m_px, 4),
                                 "mean_image_auroc": round(m_img, 4),
                                 "commit": _commit(),
                                 "finished_at": datetime.now().isoformat(timespec="seconds")},
                                indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

