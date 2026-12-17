"""Research prototype: LocalSubspaceAD-style local PCA mixture on SubspaceAD features.

This is OUR REIMPLEMENTATION of the method described in arXiv:2611.32424
(Pröll & Hegenbart, "One Subspace Is Not Enough: LocalSubspaceAD for Training-Free
Few-Shot Anomaly Detection"), not an official implementation. It reuses the
project-pinned official SubspaceAD FeatureExtractor, dataset handlers and metric
functions unchanged; only the normal-support model (local K-means + per-cluster
PCA + minimum residual scoring) is new here.

Run from repo root with the project environment. All paths are relative to the
repo root or given explicitly. The reference image can be pinned to the same
1-shot support image used by the local baseline cache.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
SUBSPACE = REPO / "third_party" / "SubspaceAD"
for p in (str(SUBSPACE), str(SUBSPACE / "src"), str(REPO / "data" / "tools" / "pylibs")):
    if p not in sys.path:
        sys.path.insert(0, p)

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

from subspacead.core.extractor import FeatureExtractor  # noqa: E402
from subspacead.data.datasets import get_dataset_handler  # noqa: E402
from subspacead.data.transforms import get_augmentation_transform  # noqa: E402
from subspacead.post_process.scoring import post_process_map  # noqa: E402
from main import compute_aupro, topk_mean  # noqa: E402 (official metric implementations)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["visa", "mvtec_ad"], default="visa")
    ap.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    ap.add_argument("--category", default="pcb3")
    ap.add_argument("--ref", default="", help="support filename inside train/good; empty => seeded random like official main")
    ap.add_argument("--model-ckpt", default="data/tools/dinov2-base")
    ap.add_argument("--image-res", type=int, default=448)
    ap.add_argument("--layers", default="-1,-2,-3,-4,-5,-6,-7,-8")
    ap.add_argument("--aug-count", type=int, default=7)
    ap.add_argument("--aug-list", nargs="+", default=["hflip", "vflip", "rotate", "color_jitter", "affine"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.99)
    ap.add_argument("--min-cluster", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--score-batch-size", type=int, default=4096)
    ap.add_argument("--kmeans-n-init", type=int, default=1)
    ap.add_argument(
        "--score-mode",
        choices=["min", "norm", "top2", "softmin"],
        default="min",
        help="min: LocalSubspaceAD-style raw min residual; norm: min residual normalized by cluster support residual; top2: mean of two smallest residuals; softmin: softmin over normalized residuals",
    )
    ap.add_argument("--tta", choices=["none", "hflip"], default="none", help="test-time horizontal-flip averaging of token score maps")
    ap.add_argument("--image-norm", choices=["none", "zscore"], default="none", help="per-image token-map normalization before upsampling")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    root = REPO / args.data_root
    handler = get_dataset_handler(args.dataset, str(root), args.category)
    train_paths = handler.get_train_paths()
    test_paths = handler.get_test_paths()
    if not train_paths or not test_paths:
        raise RuntimeError(f"empty split for {args.dataset}/{args.category}: train={len(train_paths)} test={len(test_paths)}")

    if args.ref:
        matches = [p for p in train_paths if Path(p).name == args.ref]
        if len(matches) != 1:
            raise RuntimeError(f"--ref {args.ref!r} matched {len(matches)} training files")
        ref_path = matches[0]
    else:
        paths = list(train_paths)
        random.shuffle(paths)
        ref_path = paths[0]

    aug_transform = get_augmentation_transform(args.aug_list, args.image_res) if args.aug_count > 0 else None
    ref_img = Image.open(ref_path).convert("RGB")
    support_imgs = [ref_img]
    if aug_transform is not None:
        for _ in range(args.aug_count):
            support_imgs.append(aug_transform(ref_img))

    extractor = FeatureExtractor(args.model_ckpt)
    layers = [int(x) for x in args.layers.split(",")]

    def extract(list_imgs):
        all_tokens = []
        for i in range(0, len(list_imgs), args.batch_size):
            batch = list_imgs[i : i + args.batch_size]
            tokens, (h_p, w_p), _ = extractor.extract_tokens(
                batch, args.image_res, layers, "mean", [], False, False, 0
            )
            all_tokens.append(tokens.reshape(-1, tokens.shape[-1]))
        return np.concatenate(all_tokens, 0).astype(np.float32), (h_p, w_p)

    t1 = time.perf_counter()
    support_tokens, grid = extract(support_imgs)
    n, d = support_tokens.shape
    k = min(args.k, max(1, n // args.min_cluster))
    if args.k == 1:
        k = 1
    print(f"[support] ref={Path(ref_path).name} imgs={len(support_imgs)} tokens={n} dim={d} grid={grid} k={k}", flush=True)

    km = KMeans(n_clusters=k, random_state=args.seed, n_init=args.kmeans_n_init)
    labels = km.fit_predict(support_tokens)
    components = []
    for c in range(k):
        xk = support_tokens[labels == c].astype(np.float64)
        if xk.shape[0] == 0:
            continue
        mu = xk.mean(0)
        xc = xk - mu
        # compact SVD; r <= min(D, n_c-1)
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        ev = s**2 / max(1, xk.shape[0] - 1)
        total = float(ev.sum())
        if total > 0 and args.tau > 0:
            cum = np.cumsum(ev) / total
            r = int(np.searchsorted(cum, args.tau) + 1)
        else:
            r = 0
        r = min(r, vt.shape[0])
        basis = vt[:r].T.astype(np.float32)  # (D, r)
        components.append((mu.astype(np.float32), basis))

    # Per-cluster support residual scale (in-cluster mean squared residual), used only in "norm" mode.
    scales = []
    for c, (mu, basis) in enumerate(components):
        xk = support_tokens[labels == c].astype(np.float32)
        xc = xk - mu
        d2 = (xc * xc).sum(1)
        if basis.shape[1] > 0:
            proj = xc @ basis
            d2 = d2 - (proj * proj).sum(1)
        d2 = np.maximum(d2, 0.0)
        s = float(np.mean(d2))
        scales.append(s if s > 1e-12 else 1.0)
    print(f"[fit] KMeans/PCA done in {time.perf_counter()-t1:.1f}s; clusters={len(components)}; "
          f"r_stats min/median/max={np.min([c[1].shape[1] for c in components])}/"
          f"{np.median([c[1].shape[1] for c in components])}/{np.max([c[1].shape[1] for c in components])}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    comp_t = [
        (torch.from_numpy(mu).to(device), torch.from_numpy(b).to(device),
         1.0 if args.score_mode == "min" else s)
        for (mu, b), s in zip(components, scales)
    ]

    def score_tokens(tok: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(tok.astype(np.float32, copy=False)).to(device)
        vals = []
        for mu, b, scale in comp_t:
            xc = x - mu
            d2 = (xc * xc).sum(1)
            if b.shape[1] > 0:
                proj = xc @ b
                d2 = d2 - (proj * proj).sum(1)
            d2 = torch.clamp(d2, min=0.0) / scale
            vals.append(d2)
        stack = torch.stack(vals, 0)
        if args.score_mode == "top2":
            k = min(2, stack.shape[0])
            out = torch.topk(stack, k=k, largest=False, dim=0).values.mean(0)
        elif args.score_mode == "softmin":
            temp = 0.25
            out = -temp * torch.logsumexp(-stack / temp, dim=0)
        else:
            out = stack.min(0).values
        return out.cpu().numpy()

    img_scores, img_labels, px_scores, px_gts, maps, gts = [], [], [], [], [], []
    t2 = time.perf_counter()
    test_imgs = [Image.open(p).convert("RGB") for p in test_paths]
    # Pre-extract features per batch to keep behavior aligned with main.py
    for i in range(0, len(test_imgs), args.batch_size):
        batch_pil = test_imgs[i : i + args.batch_size]
        batch_paths = test_paths[i : i + args.batch_size]
        tokens, (h_p, w_p), _ = extractor.extract_tokens(batch_pil, args.image_res, layers, "mean", [], False, False, 0)
        bsz, hp, wp, c = tokens.shape
        flat = tokens.reshape(-1, c)
        scores = np.empty(flat.shape[0], dtype=np.float32)
        for j in range(0, flat.shape[0], args.score_batch_size):
            scores[j : j + args.score_batch_size] = score_tokens(flat[j : j + args.score_batch_size])
        score_maps = scores.reshape(bsz, hp, wp)
        if args.tta == "hflip":
            flipped = []
            for im in batch_pil:
                im2 = im.copy()
                im2 = im2.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                flipped.append(im2)
            tokens2, (h_p2, w_p2), _ = extractor.extract_tokens(flipped, args.image_res, layers, "mean", [], False, False, 0)
            flat2 = tokens2.reshape(-1, c)
            scores2 = np.empty(flat2.shape[0], dtype=np.float32)
            for j in range(0, flat2.shape[0], args.score_batch_size):
                scores2[j : j + args.score_batch_size] = score_tokens(flat2[j : j + args.score_batch_size])
            maps2 = scores2.reshape(bsz, hp, wp)[:, :, ::-1]
            if maps2.shape == score_maps.shape:
                score_maps = 0.5 * (score_maps + maps2)
        for j in range(bsz):
            sm = score_maps[j]
            if args.image_norm == "zscore":
                sm = (sm - float(sm.mean())) / (float(sm.std()) + 1e-8)
            amap = post_process_map(sm, args.image_res)
            is_anomaly = ("good" not in str(batch_paths[j])) and ("Normal" not in str(batch_paths[j]))
            img_score = topk_mean(amap, frac=0.01)
            img_scores.append(float(img_score))
            img_labels.append(1 if is_anomaly else 0)
            gt_path = handler.get_ground_truth_path(batch_paths[j])
            H, W = amap.shape
            if not gt_path or not Path(gt_path).exists():
                gt = np.zeros((H, W), dtype=np.uint8)
            else:
                gt = np.array(Image.open(gt_path).convert("L").resize((W, H), Image.Resampling.NEAREST)) > 0
                gt = gt.astype(np.uint8)
            px_scores.append(amap.astype(np.float32).ravel())
            px_gts.append(gt.ravel())
            maps.append(amap.astype(np.float32))
            gts.append(gt)
        print(f"[test] {min(i+args.batch_size, len(test_imgs))}/{len(test_imgs)} in {time.perf_counter()-t2:.1f}s", flush=True)
    px_s = np.concatenate(px_scores)
    px_g = np.concatenate(px_gts)
    result = {
        "category": args.category,
        "dataset": args.dataset,
        "ref": Path(ref_path).name,
        "seed": args.seed,
        "method": "our reimplementation of LocalSubspaceAD (arXiv:2611.32424): K-means local PCA mixture, min residual; official SubspaceAD feature extractor",
        "score_mode": args.score_mode,
        "config": vars(args),
        "support_tokens": int(n),
        "k_requested": int(args.k),
        "k_used": int(len(components)),
        "r_min_median_max": [int(np.min([c[1].shape[1] for c in components])), float(np.median([c[1].shape[1] for c in components])), int(np.max([c[1].shape[1] for c in components]))],
        "n_test": len(test_paths),
        "image_auroc": float(roc_auc_score(img_labels, img_scores)),
        "image_ap": float(average_precision_score(img_labels, img_scores)),
        "pixel_auroc": float(roc_auc_score(px_g, px_s)),
        "au_pro": float(compute_aupro(maps, gts, fpr_limit=0.3, num_thresholds=300, connectivity=8)),
        "elapsed_s_extract_fit": time.perf_counter() - t1,
        "elapsed_s_test": time.perf_counter() - t2,
        "elapsed_s_total": time.perf_counter() - t0,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
