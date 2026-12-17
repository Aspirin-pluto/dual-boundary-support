"""Pilot: heterogeneous dual-backbone fusion.

Global residual: official-style SubspaceAD global PCA on DINOv2-B/14@448
(layers -1..-8, aug7), reproducing the T1 local baseline at alpha=0.
Local residual: KMeans-PCA local subspace mixture (K=128, tau=0.99) on
DINOv2-L/14-reg@448 (layers -12..-18, aug30 rotate).
Fused raw = (1-alpha) * dg + alpha * dl, each residual normalized by its
support residual median; official post_process_map and metrics are used.
Our reimplementation only.
"""
from __future__ import annotations
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
SUBSPACE = REPO / "third_party" / "SubspaceAD"
HERE = Path(__file__).resolve().parent
for p in (str(HERE), str(SUBSPACE), str(SUBSPACE / "src"), str(REPO / "data" / "tools" / "pylibs")):
    if p not in sys.path:
        sys.path.insert(0, p)
if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid
from subspacead.core.extractor import FeatureExtractor  # noqa: E402
from subspacead.data.datasets import get_dataset_handler  # noqa: E402
from subspacead.data.transforms import get_augmentation_transform  # noqa: E402
from subspacead.post_process.scoring import post_process_map  # noqa: E402
from main import compute_aupro, topk_mean  # noqa: E402
from local_subspace_fusion_probe import fit_subspaces, residuals  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["visa", "mvtec_ad"], required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--global-model", default="data/tools/dinov2-base")
    ap.add_argument("--global-layers", default="-1,-2,-3,-4,-5,-6,-7,-8")
    ap.add_argument("--global-aug-count", type=int, default=7)
    ap.add_argument("--global-aug-list", nargs="+", default=["hflip", "vflip", "rotate", "color_jitter", "affine"])
    ap.add_argument("--local-model", default="data/tools/dinov2-reg-large")
    ap.add_argument("--local-layers", default="-12,-13,-14,-15,-16,-17,-18")
    ap.add_argument("--local-aug-count", type=int, default=30)
    ap.add_argument("--local-aug-list", nargs="+", default=["rotate"])
    ap.add_argument("--image-res", type=int, default=448)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.99)
    ap.add_argument("--min-cluster", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--alphas", default="0.0,0.02,0.05,0.1,0.2")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def make_extractor_and_support(extractor, ref_img, aug_list, aug_count, image_res, layers, batch_size):
    aug = get_augmentation_transform(aug_list, image_res) if aug_count > 0 else None
    support_imgs = [ref_img] + ([aug(ref_img) for _ in range(aug_count)] if aug else [])
    toks = []
    grid = None
    for i in range(0, len(support_imgs), batch_size):
        tokens, (hp, wp), _ = extractor.extract_tokens(
            support_imgs[i:i + batch_size], image_res, layers, "mean", [], False, False, 0
        )
        grid = (hp, wp)
        toks.append(tokens.reshape(-1, tokens.shape[-1]))
    return support_imgs, np.concatenate(toks, 0).astype(np.float32), grid


def extract_batch(extractor, imgs, image_res, layers, batch_size):
    toks = []
    grid = None
    for i in range(0, len(imgs), batch_size):
        tokens, (hp, wp), _ = extractor.extract_tokens(
            imgs[i:i + batch_size], image_res, layers, "mean", [], False, False, 0
        )
        grid = (hp, wp)
        toks.append(tokens.reshape(-1, tokens.shape[-1]))
    return np.concatenate(toks, 0).astype(np.float32), grid


def main():
    args = parse()
    t0 = time.perf_counter()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    root = REPO / args.data_root
    handler = get_dataset_handler(args.dataset, str(root), args.category)
    train_paths = handler.get_train_paths(); test_paths = handler.get_test_paths()
    matches = [p for p in train_paths if Path(p).name == args.ref]
    if len(matches) != 1:
        raise RuntimeError(f"ref {args.ref!r} matched {len(matches)}")
    ref_img = Image.open(matches[0]).convert("RGB")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    glayers = [int(x) for x in args.global_layers.split(",")]
    llayers = [int(x) for x in args.local_layers.split(",")]
    ex_g = FeatureExtractor(args.global_model)
    ex_l = FeatureExtractor(args.local_model)
    _, sup_g, grid_g = make_extractor_and_support(
        ex_g, ref_img, args.global_aug_list, args.global_aug_count, args.image_res, glayers, args.batch_size
    )
    _, sup_l, grid_l = make_extractor_and_support(
        ex_l, ref_img, args.local_aug_list, args.local_aug_count, args.image_res, llayers, args.batch_size
    )
    if grid_g != grid_l:
        raise RuntimeError(f"grid mismatch {grid_g} vs {grid_l}")
    g_comps = fit_subspaces(sup_g, 1, args.tau, args.seed, args.min_cluster)
    l_comps = fit_subspaces(sup_l, args.k, args.tau, args.seed, args.min_cluster)
    scale_g = float(np.median(residuals(sup_g, g_comps, device)) + 1e-8)
    scale_l = float(np.median(residuals(sup_l, l_comps, device)) + 1e-8)
    print(f"[fit] global_tokens={len(sup_g)} local_tokens={len(sup_l)} grid={grid_g} scale_g={scale_g:.4g} scale_l={scale_l:.4g}", flush=True)
    alphas = [float(x) for x in args.alphas.split(",")]
    per_alpha = {a: {"img": [], "lbl": [], "px": [], "gt": [], "maps": []} for a in alphas}
    test_imgs = [Image.open(p).convert("RGB") for p in test_paths]
    for i in range(0, len(test_imgs), args.batch_size):
        batch = test_imgs[i:i + args.batch_size]; paths = test_paths[i:i + args.batch_size]
        tok_g, (hp, wp) = extract_batch(ex_g, batch, args.image_res, glayers, args.batch_size)
        tok_l, _ = extract_batch(ex_l, batch, args.image_res, llayers, args.batch_size)
        bs = len(batch)
        dg = residuals(tok_g, g_comps, device).reshape(bs, hp, wp) / scale_g
        dl = residuals(tok_l, l_comps, device).reshape(bs, hp, wp) / scale_l
        for j in range(bs):
            is_anom = ("good" not in str(paths[j])) and ("Normal" not in str(paths[j]))
            gt_path = handler.get_ground_truth_path(paths[j])
            for a in alphas:
                raw = (1 - a) * dg[j] + a * dl[j]
                amap = post_process_map(raw.astype(np.float32), args.image_res)
                per_alpha[a]["img"].append(float(topk_mean(amap, frac=0.01)))
                per_alpha[a]["lbl"].append(1 if is_anom else 0)
                if not gt_path or not Path(gt_path).exists():
                    gt = np.zeros(amap.shape, dtype=np.uint8)
                else:
                    gt = (np.array(Image.open(gt_path).convert("L").resize((amap.shape[1], amap.shape[0]), Image.Resampling.NEAREST)) > 0).astype(np.uint8)
                per_alpha[a]["px"].append(amap.astype(np.float32).ravel())
                per_alpha[a]["gt"].append(gt.ravel())
                per_alpha[a]["maps"].append(amap.astype(np.float32))
        print(f"[test] {min(i+args.batch_size, len(test_imgs))}/{len(test_imgs)}", flush=True)
    from sklearn.metrics import average_precision_score, roc_auc_score
    out = {
        "category": args.category, "dataset": args.dataset, "ref": Path(matches[0]).name, "seed": args.seed,
        "config": vars(args), "support_residual_medians": {"global": scale_g, "local": scale_l},
        "results": {},
    }
    for a in alphas:
        d = per_alpha[a]
        pxs = np.concatenate(d["px"]); gts = np.concatenate(d["gt"])
        maps = d["maps"]
        gts_maps = [d["gt"][k].reshape(maps[k].shape) for k in range(len(maps))]
        out["results"][str(a)] = {
            "image_auroc": float(roc_auc_score(d["lbl"], d["img"])),
            "image_ap": float(average_precision_score(d["lbl"], d["img"])),
            "pixel_auroc": float(roc_auc_score(gts, pxs)),
            "au_pro": float(compute_aupro(maps, gts_maps, fpr_limit=0.3, num_thresholds=300, connectivity=8)),
        }
        print(f"[alpha={a}] " + json.dumps(out["results"][str(a)]))
    out["elapsed_s"] = time.perf_counter() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
