"""I1: local-Mahalanobis rescoring of the 1-shot PCA residual (SubspaceAD-style).

Baseline (same features, same subspace):
    e_i = centered_i - proj(centered_i);  score_i = ||e_i||^2
Local variant:
    - project residuals onto the top-r residual PCs fitted on the 1-shot reference
    - for each test patch take its k nearest reference patches in feature space
    - score_i = (r_i - mu_l)^T (Sigma_l + lam I)^-1 (r_i - mu_l)
Both maps are produced in the same run, so the image/pixel AUROC comparison is paired.

This is a *probe*, not an official baseline: it reuses the minimal PCA 1-shot
pipeline of scripts/repro/pca_1shot.py (timm backbone, no 30-view augmentation).
Official SubspaceAD numbers remain the reference in docs/tables/t5_main_1shot.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from src.backbone import extract, grid_for, load_mask, load_model
from src.metrics import average_precision, roc_auc
from src.score import emb_avg, normalize_maps, to_score_map


def build_subspace(feats: torch.Tensor, ev: float) -> torch.Tensor:
    x = feats - feats.mean(0, keepdim=True)
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    var = (s ** 2).sum()
    keep = int(torch.searchsorted(torch.cumsum(s ** 2 / var, 0), ev)) + 1
    return vh[:keep].T.contiguous()


def residual(feats: torch.Tensor, basis: torch.Tensor, center: torch.Tensor) -> torch.Tensor:
    """Per-patch residual vector e = centered - projection, shape (..., D)."""
    centered = feats - center
    return centered - centered @ basis @ basis.T


def local_mahalanobis(
    e_test: torch.Tensor,
    cent_test: torch.Tensor,
    e_ref: torch.Tensor,
    cent_ref: torch.Tensor,
    r_dim: int,
    knn: int,
    lam: float,
) -> torch.Tensor:
    """Vectorised local Mahalanobis on residuals.

    e_test/cent_test: (M, D) test residuals / centered features.
    e_ref/cent_ref:   (N, D) reference residuals / centered features.
    Returns (M,) score.
    """
    device = e_ref.device
    mean_res = e_ref.mean(0, keepdim=True)
    xr = e_ref - mean_res
    _, _, vh = torch.linalg.svd(xr, full_matrices=False)
    r = min(r_dim, max(2, xr.shape[0] - 1))
    basis_res = vh[:r].T.contiguous()                      # (D, r)
    ref_r = (e_ref - mean_res) @ basis_res                 # (N, r)
    test_r = (e_test - mean_res) @ basis_res               # (M, r)

    # k nearest reference patches in centred feature space
    d = torch.cdist(cent_test, cent_ref)                   # (M, N)
    k = min(knn, ref_r.shape[0])
    idx = d.topk(k, largest=False).indices                 # (M, k)
    Rl = ref_r[idx]                                        # (M, k, r)
    mu = Rl.mean(1)                                        # (M, r)
    Xc = Rl - mu.unsqueeze(1)                              # (M, k, r)
    eye = torch.eye(r, device=device, dtype=Xc.dtype)
    cov = Xc.transpose(1, 2) @ Xc / max(k - 1, 1)
    scale = cov.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True)     # (M, 1)
    cov = cov + (lam * scale.clamp_min(1e-8)).unsqueeze(-1) * eye     # relative ridge
    diff = test_r - mu                                     # (M, r)
    sol = torch.linalg.solve(cov, diff.unsqueeze(-1)).squeeze(-1)
    return (diff * sol).sum(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--targets", default="")
    ap.add_argument("--model", default="vit_base_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--layers", default="-1,-2,-3,-4")
    ap.add_argument("--ev", type=float, default=0.99)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--knn", type=int, default=20)
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    raw = json.loads(Path(args.index).read_text(encoding="utf-8"))
    recs = raw["records"] if isinstance(raw, dict) else raw
    cats = sorted({r["category"] for r in recs})
    targets = [c for c in (args.targets.split(",") if args.targets else cats) if c]

    model = load_model(args.model, args.resolution)
    res = args.resolution
    grid = grid_for(res)

    rows, per_base, per_local, per_comb = [], {}, {}, {}
    for cat in targets:
        train = [r["path"] for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0]
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if not train or not test:
            print(json.dumps({"target": cat, "skipped": "missing train/test"}))
            continue

        feats = extract(model, train[:1], res)
        feats = emb_avg(feats.cuda(), grid_for(res), k=3)
        flat_ref = feats.reshape(-1, feats.shape[-1])
        center = flat_ref.mean(0, keepdim=True)
        basis = build_subspace(flat_ref, args.ev)
        cent_ref = flat_ref - center
        e_ref = cent_ref - cent_ref @ basis @ basis.T

        paths = [r["path"] for r in test]
        maps_base, maps_local, maps_comb = [], [], []
        batch = int(os.environ.get("DBS_BATCH", "6"))
        with torch.no_grad():
            for i in range(0, len(paths), batch):
                f = extract(model, paths[i:i + batch], res)
                f = emb_avg(f.cuda(), grid_for(res), k=3)
                b, p, d = f.shape
                flat = f.reshape(-1, d)
                cent = flat - center
                e = cent - cent @ basis @ basis.T
                base = e.pow(2).sum(-1).reshape(b, p)
                loc = local_mahalanobis(e, cent, e_ref, cent_ref, args.r, args.knn, args.lam)
                comb = base * loc.reshape(b, p).clamp_min(0).sqrt()   # reweight, do not replace
                maps_base.append(to_score_map(base, grid, (res, res)).cpu())
                maps_local.append(to_score_map(loc.reshape(b, p), grid, (res, res)).cpu())
                maps_comb.append(to_score_map(comb.reshape(b, p), grid, (res, res)).cpu())
        maps_base = normalize_maps(torch.cat(maps_base, 0)).numpy()
        maps_local = normalize_maps(torch.cat(maps_local, 0)).numpy()
        maps_comb = normalize_maps(torch.cat(maps_comb, 0)).numpy()

        labels = np.array([r["label"] for r in test])
        masks = np.stack([load_mask(r.get("mask"), res) for r in test]).astype(np.uint8)
        pm = masks.reshape(-1).astype(bool)

        def metrics(maps):
            px = roc_auc(pm, maps.reshape(-1))
            img = maps.reshape(len(test), -1).max(1)
            ia = roc_auc(labels, img)
            return float(ia), float(px)

        bi, bp = metrics(maps_base)
        li, lp = metrics(maps_local)
        ci, cp = metrics(maps_comb)
        per_base[cat], per_local[cat], per_comb[cat] = bp, lp, cp
        rows.append({"target": cat,
                     "base_image_auroc": round(bi, 4), "base_pixel_auroc": round(bp, 4),
                     "local_image_auroc": round(li, 4), "local_pixel_auroc": round(lp, 4),
                     "comb_image_auroc": round(ci, 4), "comb_pixel_auroc": round(cp, 4),
                     "local_delta": round(lp - bp, 4), "comb_delta": round(cp - bp, 4),
                     "n": len(test)})
        print(json.dumps(rows[-1]))

    out = {"model": args.model, "resolution": res, "ev": args.ev,
           "r": args.r, "knn": args.knn, "lam": args.lam, "layers": args.layers,
           "rows": rows,
           "mean_base_pixel_auroc": round(float(np.mean(list(per_base.values()))), 4) if per_base else None,
           "mean_local_pixel_auroc": round(float(np.mean(list(per_local.values()))), 4) if per_local else None,
           "mean_comb_pixel_auroc": round(float(np.mean(list(per_comb.values()))), 4) if per_comb else None}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("base pixel AUC", out["mean_base_pixel_auroc"],
          "| local pixel AUC", out["mean_local_pixel_auroc"],
          "| delta", None if out["mean_local_pixel_auroc"] is None else round(out["mean_local_pixel_auroc"] - out["mean_base_pixel_auroc"], 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
