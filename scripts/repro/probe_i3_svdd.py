"""I3 smoke probe: one-class SVM (RBF) on the same 1-shot patch features (SVDD-style boundary)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.backbone import extract, grid_for, load_image, load_mask, load_model
from sklearn.metrics import roc_auc_score
from src.score import emb_avg, normalize_maps, to_score_map


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--targets", default="bottle,capsule")
    ap.add_argument("--model", default="vit_base_patch14_reg4_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--nu", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from sklearn.svm import OneClassSVM

    raw = json.loads(Path(args.index).read_text(encoding="utf-8"))
    recs = raw["records"] if isinstance(raw, dict) else raw
    model = load_model(args.model, args.resolution)
    res = args.resolution
    gh, gw = grid_for(res)

    rows = []
    for cat in [c for c in args.targets.split(",") if c]:
        train = [r["path"] for r in recs if r["category"] == cat and r["split"] == "train" and r["label"] == 0]
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        if not train or not test:
            continue
        f = extract(model, train[:1], res)
        f = emb_avg(f.cuda(), grid_for(res), k=3)
        flat = f.reshape(-1, f.shape[-1]).cpu().numpy()
        clf = OneClassSVM(kernel="rbf", nu=args.nu, gamma="scale").fit(flat)
        print(json.dumps({"target": cat, "sv": int(clf.support_.size)}), flush=True)

        labels = np.array([r["label"] for r in test])
        masks = np.stack([load_mask(r.get("mask"), res) for r in test]).astype(np.uint8)
        maps = []
        for i in range(0, len(test), 6):
            paths = [r["path"] for r in test[i:i + 6]]
            fb = extract(model, paths, res)
            fb = emb_avg(fb.cuda(), grid_for(res), k=3)
            d = torch.from_numpy(-clf.decision_function(fb.reshape(-1, fb.shape[-1]).cpu().numpy())).float()
            dm = to_score_map(d.reshape(fb.shape[0], -1), (gh, gw), (res, res))
            maps.extend([dm[i] for i in range(dm.shape[0])])
        maps = normalize_maps(torch.stack(maps, 0)).numpy()
        px = roc_auc_score(masks.reshape(-1).astype(bool), maps.reshape(-1))
        im = roc_auc_score(labels, maps.reshape(len(test), -1).max(1))
        rows.append({"target": cat, "svdd_pixel": round(float(px), 4), "svdd_image": round(float(im), 4)})
        print(json.dumps(rows[-1]), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
