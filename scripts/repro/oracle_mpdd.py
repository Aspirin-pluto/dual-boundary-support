"""Diagnostic oracle-headroom probe on saved AnomalyDINO MPDD anomaly maps.

This is the formalised version of the 2026-12-15 feasibility probe.  It reads
the already saved 48x48 per-image anomaly maps (seed=0) and MPDD ground-truth
masks, resizes maps bilinearly and masks with nearest-neighbour to 448x448,
then evaluates the baseline scores and the 28x28-block oracle upper bound with
the audit metrics (P01, P30, pixel AUROC, AU-PRO300, etc.).

No model is trained or run, and no mask is ever passed to a predictor.  The
result file records the git commit, config hash, seed and timestamp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.audit_oracle import Truth, label8, oracle, top  # noqa: E402


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _resize_map(a: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(a.astype(np.float32), mode="F").resize(
            (size, size), Image.BILINEAR
        ),
        dtype=np.float32,
    )


def _read_mask(path: Path, size: int) -> np.ndarray:
    mask = np.asarray(Image.open(path).convert("L")) > 0
    return (
        np.asarray(
            Image.fromarray(mask.astype(np.uint8) * 255).resize(
                (size, size), Image.NEAREST
            )
        )
        > 0
    )


def _git(args: list[str]) -> str | None:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def _meta(cfg_path: Path, cfg: dict) -> dict:
    commit = _git(["rev-parse", "HEAD"])
    dirty = _git(["status", "--porcelain", "--untracked-files=no"])
    return {
        "experiment": cfg.get("config"),
        "description": cfg.get("description"),
        "config_path": str(cfg_path),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "code_commit": commit,
        "code_dirty_tracked": bool(dirty),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": cfg["args"].get("seed"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/audit_oracle_mpdd_anomalydino.json")
    args = ap.parse_args()

    t0 = time.time()
    cfg_path = _resolve(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    a = cfg["args"]
    maps_root = _resolve(a["maps"])
    data_root = _resolve(a["data"])
    metrics_path = _resolve(a["metrics"])
    size = int(a["resolution"])
    block = int(a.get("block", 28))
    out_path = _resolve(a["out"])

    if size % block:
        raise ValueError(f"resolution {size} is not divisible by block {block}")

    report = {}
    all_rows = []
    for cls_dir in sorted(p for p in maps_root.iterdir() if p.is_dir()):
        cls = cls_dir.name
        test_root = data_root / cls / "test"
        gt_root = data_root / cls / "ground_truth"
        s_list, y_list = [], []
        for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
            defect = defect_dir.name
            for npy in sorted((cls_dir / "test" / defect).glob("*.npy")):
                s = _resize_map(np.load(npy), size)
                if defect == "good":
                    mask = np.zeros((size, size), bool)
                else:
                    cand = gt_root / defect / f"{npy.stem}_mask.png"
                    if not cand.exists():
                        raise FileNotFoundError(cand)
                    mask = _read_mask(cand, size)
                s_list.append(s)
                y_list.append(mask)
        if not s_list:
            continue
        s = np.stack(s_list)
        y = np.stack(y_list)
        truth = Truth(y)
        img = np.asarray([top(z) for z in s], dtype=np.float64)
        base, thr = truth.evaluate(s, img)
        os_ = np.empty_like(s)
        for i, z in enumerate(s):
            os_[i] = oracle(z, label8(truth.y[i])[0], size=block)
        orc, _ = truth.evaluate(os_, img, thr)
        row = {
            "class": cls,
            "n_images": len(s),
            "base": base,
            "oracle": orc,
            "delta": {
                k: orc[k] - base[k] for k in ("P01", "P30", "pixel_auc", "PRO300")
            },
        }
        report[cls] = row
        all_rows.append(row)
        print(
            cls,
            "n=",
            len(s),
            "base P01/P30/AUC/PRO",
            round(base["P01"], 3),
            round(base["P30"], 3),
            round(base["pixel_auc"], 3),
            round(base["PRO300"], 3),
            "delta",
            {k: round(v, 3) for k, v in row["delta"].items()},
            flush=True,
        )

    keys = ("P01", "P30", "pixel_auc", "PRO300")
    macro_base = {k: float(np.mean([r["base"][k] for r in all_rows])) for k in keys}
    macro_oracle = {k: float(np.mean([r["oracle"][k] for r in all_rows])) for k in keys}
    summary = {
        "meta": _meta(cfg_path, cfg),
        "protocol": {
            "detector": "AnomalyDINO, DINOv2 ViT-S/14, 1-shot seed=0 (saved maps)",
            "dataset": "MPDD test, 6 classes",
            "map_resize": f"48x48 -> {size}x{size} bilinear (PIL)",
            "mask_resize": f"native -> {size}x{size} nearest (PIL)",
            "oracle_block": block,
            "oracle_rule": "assign scores within each block by reciprocal 8-connected GT component size; multiset preserved",
            "image_score": "top 1% mean of resized map",
            "metric_source": "src/audit_oracle.py (vendored from audit package 2026-12-14)",
            "evaluation_role": "Retrospective diagnostic upper bound; not a predictor; no test-set tuning",
        },
        "classes": report,
        "macro_base": macro_base,
        "macro_oracle": macro_oracle,
        "macro_delta": {k: macro_oracle[k] - macro_base[k] for k in keys},
        "elapsed_seconds": time.time() - t0,
    }
    if metrics_path.exists():
        mj = json.loads(metrics_path.read_text(encoding="utf-8"))
        summary["anomalydino_reference"] = {
            c: {"seg_AUROC": v["seg_AUROC"], "seg_AUPRO": v["seg_AUPRO"]}
            for c, v in mj.items()
            if isinstance(v, dict) and "seg_AUROC" in v
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("MACRO base", {k: round(v, 3) for k, v in macro_base.items()})
    print("MACRO oracle", {k: round(v, 3) for k, v in macro_oracle.items()})
    print("MACRO delta", {k: round(v, 3) for k, v in summary["macro_delta"].items()})
    print("saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
