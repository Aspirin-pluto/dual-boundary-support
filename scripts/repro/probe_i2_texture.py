"""I2 (texture-conditioned residual) / I3 (SVDD) smoke probes on the same 1-shot setup.

Same features and metrics as scripts/repro/pca_1shot.py; only the scoring rule changes,
so any delta is attributable to the probe. Report pixel AUROC + image AUROC per class.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.backbone import extract, grid_for, load_image, load_mask, load_model
from sklearn.metrics import roc_auc_score
from src.score import build_memory, emb_avg, normalize_maps, to_score_map


def _norm01(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo + 1e-12)


def _tex_map(path: str, res: int) -> np.ndarray:
    """Laplacian energy of the grayscale image, average-pooled to the patch grid."""
    from PIL import Image
    g = np.asarray(Image.open(path).convert("L").resize((res, res), Image.BICUBIC), np.float32) / 255.0
    lap = np.abs(np.gradient(g, axis=0)) + np.abs(np.gradient(g, axis=1))
    gh, gw = grid_for(res)
    pooled = lap.reshape(gh, res // gh, gw, res // gw).mean(axis=(1, 3))
    return pooled / (pooled.mean() + 1e-12)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--targets", default="bottle,capsule")
    ap.add_argument("--model", default="vit_base_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = json.loads(Path(args.index).read_text(encoding="utf-8"))
    recs = raw["records"] if isinstance(raw, dict) else raw
    model = load_model(args.model, args.resolution)
    res = args.resolution

    rows = []
    for cat in [c for c in args.targets.split(",") if c]:
        train = [r["path"] for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0]
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if not train or not test:
            continue
        f = extract(model, train[:1], res)
        f = emb_avg(f.cuda(), grid_for(res), k=3)
        flat = f.reshape(-1, f.shape[-1])
        center = flat.mean(0, keepdim=True)
        centered = flat - center
        _, s, vh = torch.linalg.svd(centered, full_matrices=False)
        var = (s ** 2).sum()
        keep = int(torch.searchsorted(torch.cumsum(s ** 2 / var, 0), 0.99)) + 1
        basis = vh[:keep].T.contiguous()
        tex_ref = _tex_map(train[0], res)

        labels = np.array([r["label"] for r in test])
        masks = np.stack([load_mask(r.get("mask"), res) for r in test]).astype(np.uint8)

        base_maps, svdd_maps, tex_deltas = [], [], []
        for i in range(0, len(test), 6):
            batch = test[i:i + 6]
            paths = [r["path"] for r in batch]
            fb = extract(model, paths, res)
            fb = emb_avg(fb.cuda(), grid_for(res), k=3)
            c = fb.reshape(-1, fb.shape[-1]) - center
            proj = c @ basis @ basis.T
            resid = (c - proj).pow(2).sum(-1).sqrt()
            gh, gw = grid_for(res)
            base_maps.append(to_score_map(resid.reshape(fb.shape[0], -1), (gh, gw), (res, res)).cpu())

            tex = np.stack([np.abs(_tex_map(p, res) - tex_ref) for p in paths])
            tex_deltas.append(torch.from_numpy(tex).float())

        base = normalize_maps(torch.cat(base_maps, 0)).numpy()
        tex = torch.cat(tex_deltas, 0)
        tex = tex / (tex.amax(dim=(1, 2), keepdim=True) + 1e-12)

        base_px = roc_auc_score(masks.reshape(-1).astype(bool), base.reshape(-1))
        base_img = roc_auc_score(labels, base.reshape(len(test), -1).max(1))
        rec = {"target": cat, "base_pixel": round(float(base_px), 4),
               "base_image": round(float(base_img), 4), "i2": {}}
        tex_up = torch.nn.functional.interpolate(tex.unsqueeze(1), size=(res, res),
                                                 mode="bilinear", align_corners=False).squeeze(1).numpy()
        for a in (0.5, 1.0, 2.0, 5.0):
            comb = base * (1.0 + a * tex_up)
            rec["i2"][str(a)] = round(float(roc_auc_score(masks.reshape(-1).astype(bool), comb.reshape(-1))), 4)
        rows.append(rec)
        print(json.dumps(rec), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
