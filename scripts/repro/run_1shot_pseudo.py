"""1-shot row for the leaderboard: f trained without any anomalous image.

The C1 protocol (run_c1.py) trains f on source-class anomalies, which is not a
1-shot setting. Here the only data a class may use is its K normal *train*
images; pseudo anomalies are cut from those images themselves:

    for a normal feature map (h*w patches) pick a b x b block,
    its patches become the abnormal side, random patches outside it the normal side.

Supports are then built exactly like the C1 arms (direct / line / shrink) and a
fresh MLP f is trained per arm on the same budget. The target test split is only
touched for scoring.

    python scripts/repro/run_1shot_pseudo.py --index data/index/mvtec.json \
        --targets bottle,cable,... --arms v7,v5line,v7shrink --seed 0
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

from src.backbone import extract, grid_for, load_mask, load_model  # noqa: E402
from src.index import load_index  # noqa: E402
from src.metrics import average_precision, roc_auc  # noqa: E402
from src.predictor import predict, train_predictor  # noqa: E402
from src.score import emb_avg  # noqa: E402

ARMS = {
    "v7": ("direct", None),      # the block patches themselves
    "v5line": ("line", 0.45),    # abnormal side pulled toward the image's class mean
    "v5line015": ("line", 0.15),
    "v7shrink": ("shrink", 0.45),
}


def _safe(v):
    v = float(v)
    return v if np.isfinite(v) else float("nan")


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def feats_of(model, paths, res, grid):
    if not paths:
        return np.zeros((0, grid[0] * grid[1], 384), np.float32)
    f = extract(model, paths, res)
    return emb_avg(f.cuda(), grid, k=3).cpu().numpy().astype(np.float32)


def blocks_from_one_map(feat: np.ndarray, grid: tuple[int, int], n_blocks: int,
                        block: int, rng: np.random.Generator):
    """Cut n_blocks pseudo anomalies out of a single normal feature map.

    Returns (normal_patches, abnormal_patches) with equal counts: for each block
    the abnormal side is the block's mean, the normal side is the mean of a
    random patch group of the same size outside the block.
    """
    h, w = grid
    m = feat.reshape(h, w, -1)
    normals, abnormals = [], []
    for _ in range(n_blocks):
        y = rng.integers(0, h - block + 1)
        x = rng.integers(0, w - block + 1)
        blk = m[y:y + block, x:x + block].reshape(-1, m.shape[-1])
        mask = np.zeros((h, w), bool)
        mask[y:y + block, x:x + block] = True
        outside = m[~mask]
        if outside.shape[0] < block * block:
            continue
        pick = rng.permutation(outside.shape[0])[: block * block]
        normals.append(outside[pick])
        abnormals.append(blk)
    if not normals:
        return None, None
    return np.concatenate(normals).astype(np.float32), np.concatenate(abnormals).astype(np.float32)


def build_supports(maps: list[np.ndarray], grid, mode, alpha, n_blocks, block, rng):
    xs, ys = [], []
    for feat in maps:
        z_n, z_a = blocks_from_one_map(feat, grid, n_blocks, block, rng)
        if z_n is None:
            continue
        mean = feat.reshape(-1, feat.shape[-1]).mean(0, keepdims=True)
        if mode == "direct":
            xs.append(z_a)
            ys.append(np.ones(len(z_a), np.float32))
            xs.append(z_n)
            ys.append(np.zeros(len(z_n), np.float32))
        elif mode == "line":
            xs.append(z_a + alpha * (mean - z_a))
            ys.append(np.ones(len(z_a), np.float32))
            xs.append(z_n + alpha * (mean - z_n))
            ys.append(np.zeros(len(z_n), np.float32))
        elif mode == "shrink":
            xs.append(z_a + alpha * (mean - z_a))
            ys.append(np.ones(len(z_a), np.float32))
            xs.append(z_n + alpha * (mean - z_n))
            ys.append(np.zeros(len(z_n), np.float32))
        else:
            raise ValueError(mode)
    return np.concatenate(xs).astype(np.float32), np.concatenate(ys).astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--targets", required=True, help="comma separated class names")
    ap.add_argument("--arms", default="v7,v5line,v5line015,v7shrink")
    ap.add_argument("--model", default="vit_base_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--blocks", type=int, default=8, help="pseudo anomalies per shot image")
    ap.add_argument("--block-size", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)

    recs = load_index(a.index)
    cats = [c.strip() for c in a.targets.split(",")]
    grid = grid_for(a.resolution)

    model = load_model(a.model, a.resolution)
    data = {}
    for cat in cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if a.max_test:
            test = test[: a.max_test]
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train"
                 and r["label"] == 0][: a.shot]
        t0 = time.time()
        tf = feats_of(model, [r["path"] for r in test], a.resolution, grid)
        sf = feats_of(model, [r["path"] for r in shots], a.resolution, grid)
        data[cat] = {
            "feats": tf,
            "masks": np.stack([load_mask(r["mask"], a.resolution) for r in test]),
            "labels": np.array([r["label"] for r in test]),
            "shots": sf,
        }
        print(f"{cat}: {tf.shape[0]} test, {sf.shape[0]} shot ({time.time()-t0:.1f}s)")

    rows, summary = [], {}
    for arm in [x.strip() for x in a.arms.split(",")]:
        mode, alpha = ARMS[arm]
        rng = np.random.default_rng(a.seed)
        maps = [d["shots"][i] for d in data.values() for i in range(d["shots"].shape[0])]
        X, y = build_supports(maps, grid, mode, alpha, a.blocks, a.block_size, rng)

        pm = rng.permutation(len(X))
        n_val = max(256, int(0.1 * len(X)))
        f = train_predictor(X[pm[n_val:]], y[pm[n_val:]], dim=X.shape[1],
                            epochs=a.epochs, seed=a.seed,
                            val=(X[pm[:n_val]], y[pm[:n_val]]))
        for cat, d in data.items():
            tf = d["feats"]
            prob = predict(f, tf.reshape(-1, tf.shape[-1]))
            maps_px = torch.nn.functional.interpolate(
                torch.from_numpy(prob.reshape(tf.shape[0], *grid)).unsqueeze(1),
                size=(a.resolution, a.resolution), mode="bilinear", align_corners=False,
            ).squeeze(1).numpy()
            y_pix = d["masks"].reshape(-1).astype(bool)
            s_pix = maps_px.reshape(-1)
            img = maps_px.reshape(maps_px.shape[0], -1).max(1)
            row = {"arm": arm, "target": cat, "supports": int(len(X)),
                   "pixel_auroc": round(_safe(roc_auc(y_pix, s_pix)), 4),
                   "pixel_ap": round(_safe(average_precision(y_pix, s_pix)), 4),
                   "image_auroc": round(_safe(roc_auc(d["labels"], img)), 4),
                   "test_images": int(len(d["labels"]))}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False))

    print("\n=== 1-shot pseudo-anomaly summary ===")
    for arm in dict.fromkeys(r["arm"] for r in rows):
        sub = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            "supports": sub[0]["supports"],
            "mean_pixel_auroc": round(float(np.nanmean([r["pixel_auroc"] for r in sub])), 4),
            "mean_image_auroc": round(float(np.nanmean([r["image_auroc"] for r in sub])), 4),
        }
        print(f"{arm:10s} supports={summary[arm]['supports']:5d} "
              f"mean pixelAUC={summary[arm]['mean_pixel_auroc']:.4f} "
              f"mean imgAUC={summary[arm]['mean_image_auroc']:.4f}")

    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(a), "rows": rows, "summary": summary,
                                 "commit": _commit(),
                                 "finished_at": datetime.now().isoformat(timespec="seconds")},
                                indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
