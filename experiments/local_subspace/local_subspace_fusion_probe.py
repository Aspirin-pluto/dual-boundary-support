"""Prototype: fuse a global subspace (K=1) and a local subspace mixture (LocalSubspaceAD-style)
at patch score level using support-calibrated residuals. Our reimplementation only."""
from __future__ import annotations
import argparse, json, random, sys, time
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
from main import compute_aupro, topk_mean  # noqa: E402
from transformers import AutoImageProcessor, AutoModel  # noqa: E402


class FastFeatureExtractor:
    """Same DINOv2 weights/processor/layer aggregation as official FeatureExtractor,
    but skips output_attentions (not needed by our method) and uses SDPA attention
    when available. Token features should match the official extractor up to
    insignificant floating-point differences."""

    def __init__(self, model_ckpt):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.processor = AutoImageProcessor.from_pretrained(model_ckpt)
        self.model = AutoModel.from_pretrained(model_ckpt).eval().to(self.device)
        try:
            self.model.set_attn_implementation("sdpa")
        except Exception:
            pass

    @torch.no_grad()
    def extract_tokens(self, pil_imgs, res, layers, agg_method, grouped_layers=None, docrop=False, use_clahe=False, dino_saliency_layer=0):
        if docrop or use_clahe:
            raise ValueError("FastFeatureExtractor supports only docrop=False, use_clahe=False")
        size = {"height": res, "width": res}
        inputs = self.processor(
            images=pil_imgs, return_tensors="pt", do_resize=True, size=size,
            do_center_crop=False, crop_size=size,
        ).to(self.device)
        outputs = self.model(**inputs, output_hidden_states=True, output_attentions=False)
        hs = outputs.hidden_states
        cfg = self.model.config
        ps = cfg.patch_size
        num_reg = getattr(cfg, "num_register_tokens", 0)
        drop_front = 1 + num_reg
        hp, wp = res // ps, res // ps
        n_expected = hp * wp
        bs = inputs.pixel_values.shape[0]
        feats = [hs[li][:, drop_front:drop_front + n_expected, :].reshape(bs, hp, wp, -1) for li in layers]
        if agg_method == "mean":
            fused = torch.stack(feats, dim=0).mean(dim=0)
        elif agg_method == "concat":
            fused = torch.cat(feats, dim=-1)
        else:
            raise ValueError(f"Unsupported agg_method {agg_method}")
        return fused.cpu().numpy(), (hp, wp), None


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["visa", "mvtec_ad"], default="visa")
    ap.add_argument("--data-root", default="data/VisA_pytorch/1cls")
    ap.add_argument("--category", default="pcb3")
    ap.add_argument("--ref", default="")
    ap.add_argument("--model-ckpt", default="data/tools/dinov2-base")
    ap.add_argument("--image-res", type=int, default=448)
    ap.add_argument("--layers", default="-1,-2,-3,-4,-5,-6,-7,-8")
    ap.add_argument("--aug-count", type=int, default=30)
    ap.add_argument("--aug-list", nargs="+", default=["rotate"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--tau", type=float, default=0.99)
    ap.add_argument("--min-cluster", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0", help="weight on local score; 0=global only, 1=local only")
    ap.add_argument("--combine", choices=["linear", "gate_switch", "gate_add", "gate_global"], default="linear")
    ap.add_argument("--q", type=float, default=0.0, help="normalized local-residual gate threshold; 0 => 99th percentile of normalized support residuals")
    ap.add_argument("--gq", type=float, default=0.95, help="support quantile for the normalized global-residual gate used by gate_global")
    ap.add_argument("--fast-attn", action="store_true", help="use FastFeatureExtractor (SDPA, no attentions) instead of official eager FeatureExtractor; token features are the same weights/processor mean-pool")
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def fit_subspaces(tokens, k, tau, seed, min_cluster, n_init=1):
    n = tokens.shape[0]
    k = min(k, max(1, n // min_cluster))
    km = KMeans(n_clusters=k, random_state=seed, n_init=n_init)
    labels = km.fit_predict(tokens)
    comps = []
    for c in range(k):
        xk = tokens[labels == c].astype(np.float64)
        if xk.shape[0] == 0:
            continue
        mu = xk.mean(0)
        xc = xk - mu
        _, s, vt = np.linalg.svd(xc, full_matrices=False)
        ev = s**2 / max(1, xk.shape[0] - 1)
        tot = float(ev.sum())
        if tot > 0 and tau > 0:
            r = int(np.searchsorted(np.cumsum(ev) / tot, tau) + 1)
        else:
            r = 0
        r = min(r, vt.shape[0])
        comps.append((mu.astype(np.float32), vt[:r].T.astype(np.float32)))
    return comps


def residuals(x, comps, device):
    xt = torch.from_numpy(x.astype(np.float32, copy=False)).to(device)
    best = None
    for mu, b in comps:
        m = torch.from_numpy(mu).to(device)
        bb = torch.from_numpy(b).to(device)
        xc = xt - m
        d2 = (xc * xc).sum(1)
        if bb.shape[1] > 0:
            pr = xc @ bb
            d2 = d2 - (pr * pr).sum(1)
        d2 = torch.clamp(d2, min=0.0)
        best = d2 if best is None else torch.minimum(best, d2)
    return best.cpu().numpy()


def main():
    args = parse()
    t0 = time.perf_counter()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    root = REPO / args.data_root
    handler = get_dataset_handler(args.dataset, str(root), args.category)
    train_paths = handler.get_train_paths(); test_paths = handler.get_test_paths()
    if not train_paths or not test_paths:
        raise RuntimeError(f"empty split {args.dataset}/{args.category}")
    if args.ref:
        matches = [p for p in train_paths if Path(p).name == args.ref]
        if len(matches) != 1:
            raise RuntimeError(f"ref {args.ref!r} matched {len(matches)}")
        ref_path = matches[0]
    else:
        paths = list(train_paths); random.shuffle(paths); ref_path = paths[0]
    aug = get_augmentation_transform(args.aug_list, args.image_res) if args.aug_count > 0 else None
    ref_img = Image.open(ref_path).convert("RGB")
    support_imgs = [ref_img] + ([aug(ref_img) for _ in range(args.aug_count)] if aug else [])
    extractor = FastFeatureExtractor(args.model_ckpt) if args.fast_attn else FeatureExtractor(args.model_ckpt)
    layers = [int(x) for x in args.layers.split(",")]
    def extract(imgs):
        toks = []
        for i in range(0, len(imgs), args.batch_size):
            tokens, (hp, wp), _ = extractor.extract_tokens(imgs[i:i+args.batch_size], args.image_res, layers, "mean", [], False, False, 0)
            toks.append(tokens.reshape(-1, tokens.shape[-1]))
        return np.concatenate(toks, 0).astype(np.float32), (hp, wp)
    support, grid = extract(support_imgs)
    n, d = support.shape
    global_comps = fit_subspaces(support, 1, args.tau, args.seed, args.min_cluster)
    local_comps = fit_subspaces(support, args.k, args.tau, args.seed, args.min_cluster)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # calibrate support residuals
    r_g = residuals(support, global_comps, device)
    r_l = residuals(support, local_comps, device)
    scale_g = float(np.median(r_g) + 1e-8)
    scale_l = float(np.median(r_l) + 1e-8)
    gate_q = float(args.q) if args.q > 0 else float(np.quantile(r_l / scale_l, 0.99))
    gate_g_q = float(np.quantile(r_g / scale_g, args.gq))
    print(f"[fit] tokens={n} dim={d} grid={grid} global_scale={scale_g:.4g} local_scale={scale_l:.4g} gate_q={gate_q:.4g} gate_g_q={gate_g_q:.4g}", flush=True)
    alphas = [float(x) for x in args.alphas.split(",")]
    per_alpha = {a: {"img": [], "lbl": [], "px": [], "gt": [], "maps": []} for a in alphas}
    test_imgs = [Image.open(p).convert("RGB") for p in test_paths]
    for i in range(0, len(test_imgs), args.batch_size):
        batch = test_imgs[i:i+args.batch_size]; paths = test_paths[i:i+args.batch_size]
        tokens, (hp, wp), _ = extractor.extract_tokens(batch, args.image_res, layers, "mean", [], False, False, 0)
        bs = tokens.shape[0]; flat = tokens.reshape(-1, tokens.shape[-1])
        dg = residuals(flat, global_comps, device).reshape(bs, hp, wp) / scale_g
        dl = residuals(flat, local_comps, device).reshape(bs, hp, wp) / scale_l
        for j in range(bs):
            is_anom = ("good" not in str(paths[j])) and ("Normal" not in str(paths[j]))
            for a in alphas:
                if args.combine == "linear":
                    raw = (1 - a) * dg[j] + a * dl[j]
                elif args.combine == "gate_switch":
                    raw = np.where(dl[j] > gate_q, dl[j], dg[j])
                elif args.combine == "gate_global":
                    raw = dg[j] + np.where(dg[j] > gate_g_q, a * dl[j], 0.0)
                else:
                    raw = dg[j] + np.where(dl[j] > gate_q, dl[j], 0.0)
                amap = post_process_map(raw.astype(np.float32), args.image_res)
                per_alpha[a]["img"].append(float(topk_mean(amap, frac=0.01)))
                per_alpha[a]["lbl"].append(1 if is_anom else 0)
                gt_path = handler.get_ground_truth_path(paths[j])
                if not gt_path or not Path(gt_path).exists():
                    gt = np.zeros(amap.shape, dtype=np.uint8)
                else:
                    gt = (np.array(Image.open(gt_path).convert("L").resize((amap.shape[1], amap.shape[0]), Image.Resampling.NEAREST)) > 0).astype(np.uint8)
                per_alpha[a]["px"].append(amap.astype(np.float32).ravel())
                per_alpha[a]["gt"].append(gt.ravel())
                per_alpha[a]["maps"].append(amap.astype(np.float32))
        print(f"[test] {min(i+args.batch_size, len(test_imgs))}/{len(test_imgs)}", flush=True)
    out = {
        "category": args.category, "dataset": args.dataset, "ref": Path(ref_path).name, "seed": args.seed,
        "config": vars(args), "support_tokens": int(n), "support_residual_medians": {"global": scale_g, "local": scale_l},
        "results": {},
    }
    for a in alphas:
        d = per_alpha[a]
        pxs = np.concatenate(d["px"]); gts = np.concatenate(d["gt"])
        gt_maps = [np.reshape(g, None) for g in []]
        # recompute GT maps for AU-PRO from per-image ravel
        maps = d["maps"]; gts_maps = []
        off = 0
        for im in range(len(maps)):
            sz = maps[im].size
            gts_maps.append(d["gt"][im].reshape(maps[im].shape))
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
