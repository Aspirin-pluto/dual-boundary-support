"""One-shot PCA-subspace baseline (SubspaceAD-style) on a timm backbone.

Why this exists: the official SubspaceAD code needs a HuggingFace-format checkpoint,
and the HF cache is not writable in this sandbox. This script re-implements the
minimal core of the paper -- PCA on 1-shot normal patch features, score = residual
norm to the subspace -- so a second, locally-loadable backbone can be compared
under the *same* pipeline and the same evaluation code.

It is labelled "ours-repro" wherever its numbers appear; it is not a substitute for
the official implementation and must not be presented as one.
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
    """Orthonormal basis of the leading principal directions (patch, dim)."""
    x = feats - feats.mean(0, keepdim=True)
    # economy SVD: rows = patches, so right singular vectors are feature directions
    _, s, vh = torch.linalg.svd(x, full_matrices=False)
    var = (s ** 2).sum()
    keep = int(torch.searchsorted(torch.cumsum(s ** 2 / var, 0), ev)) + 1
    return vh[:keep].T.contiguous()


def residual_maps(feats: torch.Tensor, basis: torch.Tensor, center: torch.Tensor,
                  res: int) -> torch.Tensor:
    centered = feats - center
    proj = centered @ basis @ basis.T
    resid = (centered - proj).pow(2).sum(-1).sqrt()
    return to_score_map(resid, grid_for(res), (res, res))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--targets", default="")
    ap.add_argument("--model", default="vit_base_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--layers", default="-1,-2,-3,-4")
    ap.add_argument("--ev", type=float, default=0.99)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import json as _json
    raw = _json.loads(Path(args.index).read_text(encoding="utf-8"))
    recs = raw["records"] if isinstance(raw, dict) else raw
    cats = sorted({r["category"] for r in recs})
    targets = [c for c in (args.targets.split(",") if args.targets else cats) if c]

    model = load_model(args.model, args.resolution)
    res = args.resolution
    layers = [int(x) for x in args.layers.split(",")]

    per, rows = {}, []
    for cat in targets:
        train = [r["path"] for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0]
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if not train or not test:
            print(json.dumps({"target": cat, "skipped": "missing train/test"}))
            continue
        feats = extract(model, train[:1], res)
        feats = emb_avg(feats.cuda(), grid_for(res), k=3)
        flat = feats.reshape(-1, feats.shape[-1])
        center = flat.mean(0, keepdim=True)
        basis = build_subspace(flat, args.ev)
        print(json.dumps({"target": cat, "basis": int(basis.shape[1]), "patches": int(flat.shape[0])}))

        paths = [r["path"] for r in test]
        maps = []
        batch = int(os.environ.get("DBS_BATCH", "6"))
        for i in range(0, len(paths), batch):
            f = extract(model, paths[i:i + batch], res)
            f = emb_avg(f.cuda(), grid_for(res), k=3)
            maps.append(residual_maps(f.reshape(-1, f.shape[-1]).reshape(f.shape[0], -1, f.shape[-1]),
                                      basis, center, res).cpu())
        maps = torch.cat(maps, 0)
        maps_np = normalize_maps(maps).numpy()
        labels = np.array([r["label"] for r in test])
        masks = np.stack([load_mask(r.get("mask"), res) for r in test]).astype(np.uint8)
        px = roc_auc(masks.reshape(-1).astype(bool), maps_np.reshape(-1))
        pap = average_precision(masks.reshape(-1).astype(bool), maps_np.reshape(-1))
        img = maps_np.reshape(len(test), -1).max(1)
        i_auc = roc_auc(labels, img)
        per[cat] = i_auc
        rows.append({"target": cat, "image_auroc": round(float(i_auc), 4),
                     "pixel_auroc": round(float(px), 4),
                     "pixel_ap": round(float(pap), 4), "n": len(test)})
        print(json.dumps({"target": cat, "image_auroc": round(float(i_auc), 4),
                          "pixel_auroc": round(float(px), 4)}))

    out = {"model": args.model, "resolution": res, "ev": args.ev, "layers": args.layers,
           "rows": rows, "mean_image_auroc": round(float(np.mean(list(per.values()))), 4) if per else None,
           "mean_pixel_auroc": round(float(np.mean([r["pixel_auroc"] for r in rows])), 4) if rows else None}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("mean image AUC", out["mean_image_auroc"], "| mean pixel AUC", out["mean_pixel_auroc"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
