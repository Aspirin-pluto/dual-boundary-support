#!/usr/bin/env python
"""Gate 0: how much image-level headroom is available from fixed aggregation rules?

Inputs are cached official SubspaceAD anomaly maps per MVTec class:
    <cache>/<class>/scores.npy      (N, H, W) continuous anomaly maps
    <cache>/<class>/image_scores.npy (N,) official image scores
    <cache>/<class>/labels.npy      (N,) 0=normal, 1=anomaly
    <cache>/<class>/order.json      image order (for traceability)
labels are used ONLY for evaluation and for a cross-validated supervised-
aggregation oracle diagnostic; they never enter a fixed aggregation rule.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]
TOPPCT = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10]
TOPK = [1, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]


def top_fraction_mean(flat, frac):
    k = max(1, int(flat.size * frac))
    return float(np.partition(flat, -k)[-k:].mean())


def topk_mean(flat, k):
    k = max(1, min(int(k), flat.size))
    return float(np.partition(flat, -k)[-k:].mean())


def features_for_map(s):
    flat = np.asarray(s, dtype=np.float64).ravel()
    mean = float(flat.mean())
    std = float(flat.std()) + 1e-12
    med = float(np.median(flat))
    qs = {q: float(np.quantile(flat, q)) for q in (0.5, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.999)}
    f = {}
    f["max"] = float(flat.max())
    f["mean"] = mean
    f["std"] = std
    f["median"] = med
    for q, v in qs.items():
        f[f"q{q}"] = v
    for p in TOPPCT:
        f[f"toppct_{p}"] = top_fraction_mean(flat, p / 100.0)
    for k in TOPK:
        f[f"topk_{k}"] = topk_mean(flat, k)
    base = f["toppct_1"]
    f["rel_top1_minus_mean_over_std"] = (base - mean) / std
    f["rel_top1_minus_median_over_std"] = (base - med) / std
    f["rel_top1_div_mean"] = base / (mean + 1e-12)
    f["rel_top1_div_q99"] = base / (qs[0.99] + 1e-12)
    f["rel_top0p1_div_q99"] = f["toppct_0.1"] / (qs[0.99] + 1e-12)
    f["rel_top0p1_minus_median_over_std"] = (f["toppct_0.1"] - med) / std
    return f


def metric(y, s):
    return float(100.0 * roc_auc_score(y, s)), float(100.0 * average_precision_score(y, s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cache = Path(cfg["cache_root"])
    classes = list(cfg.get("classes", CLASSES))
    repo_root = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo_root, text=True).strip())
    except Exception:
        commit, dirty = None, None

    class_rows = []
    feature_names = None
    for cls in classes:
        p = cache / cls
        scores = np.load(p / "scores.npy")
        labels = np.load(p / "labels.npy").astype(int)
        image_scores = np.load(p / "image_scores.npy").astype(float)
        n = len(labels)
        if not (len(scores) == n == len(image_scores)):
            raise ValueError(f"{cls}: inconsistent lengths")
        if len(np.unique(labels)) < 2:
            raise ValueError(f"{cls}: need both classes")
        feats = [features_for_map(s) for s in scores]
        if feature_names is None:
            feature_names = list(feats[0].keys())
        X = np.array([[f[k] for k in feature_names] for f in feats])
        base_auc, base_ap = metric(labels, image_scores)
        top1 = np.array([f["toppct_1"] for f in feats])
        max_abs_diff = float(np.max(np.abs(top1 - image_scores)))
        row = {
            "class": cls,
            "n": n,
            "n_pos": int(labels.sum()),
            "baseline_official_image_scores_auc": base_auc,
            "baseline_official_image_scores_ap": base_ap,
            "top1_cached_vs_official_max_abs_diff": max_abs_diff,
        }
        for name in feature_names:
            vals = np.array([f[name] for f in feats])
            if np.allclose(vals, vals[0]):
                row[f"{name}__auc"] = None
                row[f"{name}__ap"] = None
            else:
                a, b = metric(labels, vals)
                row[f"{name}__auc"] = a
                row[f"{name}__ap"] = b
        skf = StratifiedKFold(n_splits=int(cfg["cv_folds"]), shuffle=True, random_state=42)
        oof = np.zeros(n)
        for tr, va in skf.split(X, labels):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="liblinear"),
            )
            clf.fit(X[tr], labels[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        a, b = metric(labels, oof)
        row["cv_supervised_agg_auc"] = a
        row["cv_supervised_agg_ap"] = b
        class_rows.append(row)

    names = feature_names + ["baseline_official"]
    macro = {}
    for name in names:
        aucs, aps = [], []
        for row in class_rows:
            if name == "baseline_official":
                aucs.append(row["baseline_official_image_scores_auc"])
                aps.append(row["baseline_official_image_scores_ap"])
            elif row.get(f"{name}__auc") is not None:
                aucs.append(row[f"{name}__auc"])
                aps.append(row[f"{name}__ap"])
        macro[name] = {
            "auc": float(np.mean(aucs)) if aucs else None,
            "ap": float(np.mean(aps)) if aps else None,
            "n_classes_available": len(aucs),
        }
    macro["cv_supervised_agg"] = {
        "auc": float(np.mean([r["cv_supervised_agg_auc"] for r in class_rows])),
        "ap": float(np.mean([r["cv_supervised_agg_ap"] for r in class_rows])),
        "n_classes_available": len(class_rows),
    }
    baseline = macro["baseline_official"]
    ranked_auc = sorted(
        [(k, v) for k, v in macro.items() if v["auc"] is not None],
        key=lambda kv: kv[1]["auc"], reverse=True,
    )
    ranked_ap = sorted(
        [(k, v) for k, v in macro.items() if v["ap"] is not None],
        key=lambda kv: kv[1]["ap"], reverse=True,
    )
    out = {
        "meta": {
            "experiment": cfg["experiment"],
            "purpose": cfg["purpose"],
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "commit": commit,
            "dirty": dirty,
            "config_path": str(Path(args.config).resolve()),
            "config_sha256": __import__("hashlib").sha256(Path(args.config).read_bytes()).hexdigest(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
            "dataset": cfg["dataset"],
            "detector": cfg["detector"],
            "cache_root": str(cache),
            "classes": classes,
            "n_classes": len(classes),
            "n_images": int(sum(r["n"] for r in class_rows)),
            "cv_folds": cfg["cv_folds"],
        },
        "macro": macro,
        "baseline_macro": baseline,
        "best_fixed_by_auc": ranked_auc[:10],
        "best_fixed_by_ap": ranked_ap[:10],
        "per_class": class_rows,
    }
    out_path = repo_root / cfg["output"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({
        "commit": commit,
        "dirty": dirty,
        "baseline_macro": baseline,
        "cv_supervised_agg": macro["cv_supervised_agg"],
        "best_fixed_by_auc": ranked_auc[:8],
        "best_fixed_by_ap": ranked_ap[:8],
        "output": str(out_path),
    }, indent=2))


if __name__ == "__main__":
    main()
