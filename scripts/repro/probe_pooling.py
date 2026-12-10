"""Aggregation probe: which image-level pooling rule is robust to normal-image outliers?

Motivation (MPDD/LOCO): pixel AUROC is high but image AUROC < 0.5 on several classes,
so the defect is localised but `max` is hijacked by a few normal patches (shading/specular).
This probe computes one anomaly map per test image and evaluates several poolings offline,
plus a self-normalised variant (map z-scored by its own median/MAD).

Probe only: it reuses our feature/PCA code (not the official runner), so numbers are
comparable *within* this script, not to the paper table.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backbone import extract, grid_for, load_model  # noqa: E402
from src.score import emb_avg, normalize_maps, to_score_map  # noqa: E402


def _iter_mpdd(root: Path):
    for cat in sorted(p.name for p in root.iterdir() if p.is_dir()):
        train = sorted((root / cat / "train_good").glob("*.png"))
        if not train:
            continue
        test = [(p, 0) for p in sorted((root / cat / "test_good").glob("*.png"))]
        for d in sorted(p for p in (root / cat / "test").iterdir() if p.is_dir()):
            test += [(p, 1) for p in sorted(d.glob("*.png"))]
        yield cat, train, test


def _iter_loco(root: Path):
    for cat in sorted(p.name for p in root.iterdir() if p.is_dir()):
        train = sorted((root / cat / "train" / "good").glob("*.png"))
        if not train:
            continue
        test = [(p, 0) for p in sorted((root / cat / "test" / "good").glob("*.png"))]
        for d in ("logical_anomalies", "structural_anomalies"):
            test += [(p, 1) for p in sorted((root / cat / "test" / d).glob("*.png"))]
        yield cat, train, test


def _pool(map2d: np.ndarray) -> dict:
    flat = np.sort(map2d.reshape(-1))
    n = flat.size
    med = float(np.median(flat))
    mad = float(np.median(np.abs(flat - med))) + 1e-9
    k1 = max(1, int(n * 0.01))
    out = {
        "max": float(flat[-1]),
        "mean": float(flat.mean()),
        "p99": float(np.percentile(flat, 99)),
        "mtop5": float(flat[-5:].mean()),
        "top1p": float(flat[-k1:].mean()),
    }
    out["zmax"] = (out["max"] - med) / mad
    out["ztop1p"] = (out["top1p"] - med) / mad
    out["frac3"] = float((flat > med + 3 * mad).mean())
    # coherence: average-pool then max -> isolated outlier patches are diluted,
    # a spatially connected anomaly region survives.
    h, w = map2d.shape
    for k in (8, 16, 32):
        if h % k or w % k:
            continue
        sm = map2d.reshape(h // k, k, w // k, k).mean(axis=(1, 3))
        out[f"smax{k}"] = float(sm.max())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["mpdd", "loco"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--classes", default="")
    ap.add_argument("--model", default="data/tools/dinov2-base")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model = load_model(args.model, args.resolution)
    res = args.resolution
    gh, gw = grid_for(res)
    want = [c for c in args.classes.split(",") if c]

    rows = []
    it = _iter_mpdd(Path(args.root)) if args.dataset == "mpdd" else _iter_loco(Path(args.root))
    for cat, train, test in it:
        if want and cat not in want:
            continue
        f = extract(model, [str(train[0])], res)
        f = emb_avg(f.cuda(), (gh, gw), k=3)
        flat = f.reshape(-1, f.shape[-1])
        center = flat.mean(0, keepdim=True)
        centered = flat - center
        _, s, vh = torch.linalg.svd(centered, full_matrices=False)
        var = (s ** 2).sum()
        keep = int(torch.searchsorted(torch.cumsum(s ** 2 / var, 0), 0.99)) + 1
        basis = vh[:keep].T.contiguous()

        labels, pools = [], []
        for i in range(0, len(test), 6):
            batch = test[i:i + 6]
            fb = extract(model, [str(p) for p, _ in batch], res)
            fb = emb_avg(fb.cuda(), (gh, gw), k=3)
            c = fb.reshape(-1, fb.shape[-1]) - center
            proj = c @ basis @ basis.T
            resid = (c - proj).pow(2).sum(-1).sqrt()
            maps = to_score_map(resid.reshape(fb.shape[0], -1), (gh, gw), (res, res)).cpu()
            maps = normalize_maps(maps).numpy()
            for m in maps:
                pools.append(_pool(m))
            labels += [lab for _, lab in batch]

        y = np.array(labels)
        rec = {"target": cat, "n": len(test)}
        for k in pools[0]:
            rec[k] = round(float(roc_auc_score(y, [p[k] for p in pools])), 4)
        rows.append(rec)
        print(json.dumps(rec), flush=True)

    keys = list(rows[0].keys())[2:]
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    print(json.dumps({"average": mean}, ensure_ascii=False), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rows": rows, "average": mean}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
