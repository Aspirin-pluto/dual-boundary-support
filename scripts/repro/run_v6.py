"""v6 -- frozen support conditioning at inference (the cell the proposal calls "ours").

Every arm run today trained a classifier on supports or on anchors. v6 keeps the weights
frozen and instead synthesises supports *per test image* at inference time, then lets them
re-read the patch scores. It is the literal form of the audit's Prediction 2
("generated supports improve beyond direct anchors"), and the only untested cell of
configs/matrix.json.

Per target image (no labels available in the 1-shot setting):
  1. patch memory scores s0 from the 1-shot normal support set;
  2. pick top-k / bottom-k patches as pseudonymous abnormal/normal anchors;
  3. pair them (src.support.pair_anchors), walk each segment with the frozen source f0
     and place one support pair at the boundary crossing (src.anchor.place_supports);
  4. score patches with a signed prototype margin  s(z) = d(z, Zneg) - d(z, Zpos),
     so patches nearer the abnormal-side supports rank higher.

Reported arms: memory (the 1-shot baseline), v6 (support readout alone), v6mem (rank
average of the two). Frozen f0 is trained once on the source domain, exactly as in C1b;
no target labels, no target gradients, no retraining.

Usage:
    python scripts/run_v6.py --index data/index/visa_1cls.json \
        --target capsules,candle,cashew,macaroni1 --out runs/v6/v6.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run_c1b as c1b  # noqa: E402
import run_p2  # noqa: E402
from src.anchor import place_supports  # noqa: E402
from src.backbone import grid_for, load_mask, load_model, memory_from  # noqa: E402
from src.index import load_index  # noqa: E402
from src.predictor import predict, train_predictor  # noqa: E402
from src.support import pair_anchors, select_anchors  # noqa: E402


def score_fn_of(f0):
    def score_fn(z):
        return predict(f0, np.atleast_2d(z)).reshape(-1)
    return score_fn


def support_banks(f0, feats, scores, grid, k=8, eps=0.03, tau=0.5, tol=0.10):
    """One (Zneg, Zpos) bank per image, or None when no pair reaches the boundary."""
    xy = c1b.coords(grid)
    score_fn = score_fn_of(f0)
    banks, stats = [], {"crossed": 0, "near": 0, "dropped": 0, "start_crossed": 0,
                        "degenerate": 0, "pairs": 0}
    for i in range(feats.shape[0]):
        idx_n, idx_a = select_anchors(scores[i], None, max_abn=k)
        if idx_n.size == 0 or idx_a.size == 0:
            banks.append((None, None))
            continue
        zn, za = feats[i][idx_n], feats[i][idx_a]
        pairs = pair_anchors(zn, za, xy[idx_n], xy[idx_a])
        ne, po = [], []
        for a_i, n_i in pairs:
            stats["pairs"] += 1
            out = place_supports(score_fn, zn[n_i], za[a_i], tau=tau, eps=eps, n=33, tol=tol)
            stats[out["kind"] if out["kind"] in stats else "degenerate"] += 1
            if out["ok"]:
                ne.append(np.asarray(out["z_neg"], np.float32))
                po.append(np.asarray(out["z_pos"], np.float32))
        banks.append((np.stack(ne) if ne else None, np.stack(po) if po else None))
    return banks, stats


def readout(feats, bank):
    """Signed prototype margin per patch; falls back to the memory score shape."""
    zn, zp = bank
    if zn is None and zp is None:
        return None
    t = torch.from_numpy(feats)
    if zp is None:
        return -torch.cdist(t, torch.from_numpy(zn)).min(1).values.numpy()
    if zn is None:
        return torch.cdist(t, torch.from_numpy(zp)).min(1).values.numpy()
    d_neg = torch.cdist(t, torch.from_numpy(zn)).min(1).values.numpy()
    d_pos = torch.cdist(t, torch.from_numpy(zp)).min(1).values.numpy()
    return (d_neg - d_pos).astype(np.float32)


def to_maps(arr, res, grid):
    flat = arr.reshape(arr.shape[0], 1, grid[0], grid[1]).astype(np.float32)
    return torch.nn.functional.interpolate(
        torch.from_numpy(flat), size=(res, res),
        mode="bilinear", align_corners=False).squeeze(1).numpy()


def rank01(v):
    r = np.empty_like(v, dtype=np.float64)
    order = np.argsort(v)
    r[order] = np.arange(v.size)
    return (r / max(v.size - 1, 1)).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--source", default="pcb1,pcb2,pcb3,pcb4")
    ap.add_argument("--target", default="capsules,candle,cashew,macaroni1")
    ap.add_argument("--model", default="vit_small_patch14_dinov2.lvd142m")
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--max-source", type=int, default=40)
    ap.add_argument("--max-anom", type=int, default=60)
    ap.add_argument("--max-pairs", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--shot", type=int, default=1)
    ap.add_argument("--k", type=int, default=8, help="pseudo anchors per side per image")
    ap.add_argument("--eps", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    recs = load_index(args.index)
    src_cats = [c.strip() for c in args.source.split(",")]
    tgt_cats = [c.strip() for c in args.target.split(",")]
    grid = grid_for(args.resolution)
    rng = np.random.default_rng(args.seed)

    src_normals = [r for r in recs if r["category"] in src_cats and r["split"] == "train"]
    src_anoms = [r for r in recs if r["category"] in src_cats and r["split"] == "test" and r["label"] == 1]
    perm = rng.permutation(len(src_normals))
    half = len(perm) // 2
    mem_paths = [src_normals[i]["path"] for i in perm[:half]][:400]
    anchor_normals = [src_normals[i] for i in perm[half:]][: args.max_source]
    anom_sel = [src_anoms[i] for i in rng.permutation(len(src_anoms))[: args.max_anom]]

    t0 = time.time()
    model = load_model(args.model, args.resolution)
    memory = memory_from(model, mem_paths, args.resolution, 0.01, args.seed)
    feats_a = c1b.feats_of(model, [r["path"] for r in anom_sel], args.resolution, grid, dim=model.embed_dim)
    masks_a = [load_mask(r["mask"], args.resolution) for r in anom_sel]
    feats_n = c1b.feats_of(model, [r["path"] for r in anchor_normals], args.resolution, grid, dim=model.embed_dim)
    scores = c1b.scores_of(feats_a, memory)

    X7, y7 = c1b.direct_supports(feats_a, masks_a, feats_n, scores, grid, args.max_pairs, args.seed)
    pm = np.random.default_rng(args.seed).permutation(len(X7))
    n_val = int(min(max(64, 0.1 * len(X7)), max(16, 0.3 * len(X7))))
    f0 = train_predictor(X7[pm[n_val:]], y7[pm[n_val:]], dim=X7.shape[1], epochs=args.epochs,
                         seed=args.seed, val=(X7[pm[:n_val]], y7[pm[:n_val]]))
    s7 = predict(f0, X7).reshape(-1)
    tau = float((np.median(s7[y7 < 0.5]) + np.median(s7[y7 >= 0.5])) / 2)
    print(f"frozen f0 ready {time.time() - t0:.1f}s  tau={tau:.4f}  v7-supports={len(X7)}", flush=True)

    rows = []
    for cat in tgt_cats:
        test = [r for r in recs if r["category"] == cat and r["split"] == "test"]
        shots = [r for r in recs if r["category"] == cat and r["split"] == "train"
                 and r["label"] == 0][: args.shot]
        tf = c1b.feats_of(model, [r["path"] for r in test], args.resolution, grid, dim=model.embed_dim)
        masks = np.stack([load_mask(r["mask"], args.resolution) for r in test])
        labels = np.array([r["label"] for r in test])
        mem_t = memory_from(model, [r["path"] for r in shots], args.resolution, 0.01, args.seed)
        s_m = c1b.scores_of(tf, mem_t)

        banks, st = support_banks(f0, tf, s_m, grid, k=args.k, eps=args.eps, tau=tau)
        filled = sum(1 for n, p in banks if n is not None and p is not None)
        vals = [readout(tf[i], banks[i]) for i in range(tf.shape[0])]
        got = np.array([v is not None for v in vals])
        v6 = s_m.copy()
        for i, v in enumerate(vals):
            if v is not None:
                v6[i] = v  # images without any support fall back to memory
        v6m = 0.5 * rank01(v6.reshape(-1)).reshape(v6.shape) + 0.5 * rank01(s_m.reshape(-1)).reshape(s_m.shape)

        y_pix = masks.reshape(-1).astype(bool)
        for name, pix in (("memory", to_maps(s_m, args.resolution, grid)),
                          ("v6", to_maps(v6, args.resolution, grid)),
                          ("v6mem", to_maps(v6m, args.resolution, grid))):
            m = run_p2.metrics_block(pix.reshape(-1), y_pix, masks, labels, 16)
            m.update({"arm": name, "target": cat, "banks": filled, "images": int(len(test)),
                      "no_support_images": int((~got).sum())})
            rows.append(m)
        print(json.dumps({"target": cat, "banks": filled, "no_support": int((~got).sum()),
                          **{f"{k}": round(v, 4) for k, v in st.items()}}, ensure_ascii=False), flush=True)

    print("\n=== v6 summary (mean over targets) ===")
    for a in ("memory", "v6", "v6mem"):
        sub = [r for r in rows if r["arm"] == a]
        print(f"{a:7s} pixAP={np.nanmean([r['pixel_ap'] for r in sub]):.4f} "
              f"pixAUC={np.nanmean([r['pixel_auroc'] for r in sub]):.4f} "
              f"bandAP={np.nanmean([r['band_ap'] for r in sub]):.4f} "
              f"bandAUC={np.nanmean([r['band_auroc'] for r in sub]):.4f} "
              f"imgAUC={np.nanmean([r['image_auroc'] for r in sub]):.4f}")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"args": vars(args), "rows": rows}, indent=1, ensure_ascii=False),
                     encoding="utf-8")
        print(f"saved -> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
