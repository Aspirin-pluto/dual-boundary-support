"""Fair 1-shot row: official SubspaceAD support protocol (DINOv2-G @672, 30 rotated
views per support image, patch-PCA subspace at 99% variance) with our residual
scoring. The only way to compare with the paper table is to feed the same support
budget into the same backbone at the same resolution.

Usage:
    python scripts/repro/subspace_official.py --index data/index/mvtec.json \
        --targets bottle --resolution 672 --views 30 --out runs/official/bottle.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.backbone import grid_for, load_image, load_mask, load_model
from sklearn.metrics import roc_auc_score
from src.score import normalize_maps, to_score_map, emb_avg

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _prep(pil: Image.Image, res: int) -> torch.Tensor:
    im = pil.convert("RGB").resize((res, res), Image.BICUBIC)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr).permute(2, 0, 1)


def views_of(path: str, n: int) -> list[Image.Image]:
    im = Image.open(path).convert("RGB")
    step = 360.0 / n
    return [im.rotate(k * step, resample=Image.BICUBIC, fillcolor=(255, 255, 255)) for k in range(n)]


def _tex_map(path: str, res: int) -> np.ndarray:
    """Gradient-magnitude texture energy on grayscale, average-pooled to the patch grid."""
    g = np.asarray(Image.open(path).convert("L").resize((res, res), Image.BICUBIC), np.float32) / 255.0
    lap = np.abs(np.gradient(g, axis=0)) + np.abs(np.gradient(g, axis=1))
    gh, gw = grid_for(res)
    pooled = lap.reshape(gh, res // gh, gw, res // gw).mean(axis=(1, 3))
    return pooled / (pooled.mean() + 1e-12)


@torch.no_grad()
def feat(model, pils: list[Image.Image], res: int, batch: int = 1) -> torch.Tensor:
    out = []
    for i in range(0, len(pils), batch):
        x = torch.stack([_prep(p, res) for p in pils[i:i + batch]]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model.forward_features(x).float().cpu())
    return torch.cat(out, 0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--targets", default="bottle")
    ap.add_argument("--model", default="vit_giant_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=672)
    ap.add_argument("--views", type=int, default=30)
    ap.add_argument("--texture-alpha", type=float, default=0.0,
                    help="I2 texture factor alpha; 0 disables (base row only)")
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

        pils = views_of(train[0], args.views)
        fv = feat(model, pils, res)  # (V, P, D)
        V, P, D = fv.shape
        f = fv.reshape(-1, D)
        mean = f.mean(0, keepdim=True)
        x = f - mean
        cov = x.T @ x / x.shape[0]
        evals, evecs = torch.linalg.eigh(cov)
        order = torch.argsort(evals, descending=True)
        evals, evecs = evals[order], evecs[:, order]
        cum = evals.cumsum(0) / evals.sum()
        keep = int(torch.searchsorted(cum, 0.99)) + 1
        basis = evecs[:, :keep].contiguous()

        labels = np.array([r["label"] for r in test])
        masks = np.stack([load_mask(r.get("mask"), res) for r in test]).astype(np.uint8)

        tex_ref = _tex_map(train[0], res)
        maps, texs = [], []
        for i in range(0, len(test), 2):
            chunk = [r["path"] for r in test[i:i + 2]]
            ft = feat(model, [Image.open(p) for p in chunk], res)
            c = ft.reshape(-1, D) - mean
            proj = c @ basis @ basis.T
            resid = (c - proj).pow(2).sum(-1).sqrt()
            maps.append(to_score_map(resid.reshape(ft.shape[0], -1), grid_for(res), (res, res)))
            texs.extend([np.abs(_tex_map(p, res) - tex_ref) for p in chunk])

        base = normalize_maps(torch.cat(maps, 0)).numpy()
        rec = {"target": cat, "views": V, "patches_per_view": P, "pca_dim": keep,
               "pixel": round(roc_auc_score(masks.reshape(-1).astype(bool), base.reshape(-1)), 4),
               "image": round(roc_auc_score(labels, base.reshape(len(test), -1).max(1)), 4)}
        if args.texture_alpha:
            tex = np.stack(texs).astype(np.float32)
            tex = tex / (tex.reshape(len(tex), -1).max(1)[:, None, None] + 1e-12)
            tex_up = torch.nn.functional.interpolate(
                torch.from_numpy(tex).unsqueeze(1), size=(res, res),
                mode="bilinear", align_corners=False).squeeze(1).numpy()
            comb = base * (1.0 + args.texture_alpha * tex_up)
            rec["pixel_tex"] = round(roc_auc_score(masks.reshape(-1).astype(bool), comb.reshape(-1)), 4)
            rec["image_tex"] = round(roc_auc_score(labels, comb.reshape(len(test), -1).max(1)), 4)
        rows.append(rec)
        print(json.dumps(rec), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
