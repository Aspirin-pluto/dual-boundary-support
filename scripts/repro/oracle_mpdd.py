"""Diagnostic oracle-headroom probe on saved AnomalyDINO MPDD anomaly maps.

This is the formalised version of the 2026-12-15 feasibility probe. It reads
the already saved 48x48 per-image anomaly maps (seed=0) and MPDD ground-truth
masks, resizes maps bilinearly and masks with nearest-neighbour to 448x448,
then evaluates the baseline scores and the 28x28-block oracle upper bound with
the audit metrics (P01, P30, pixel AUROC, AU-PRO300, etc.).

The script verifies the complete per-class image/map/mask correspondence and
records sample identities, shapes and input hashes in the output. No model is
trained or run, and no mask is ever passed to a predictor. By default it writes
to ``runs/audit/reproduced/`` and refuses to overwrite the archived evidence
at ``runs/audit/oracle_mpdd_anomalydino.json``.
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

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ARCHIVED_OUTPUT = "runs/audit/oracle_mpdd_anomalydino.json"


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _display_path(path: Path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
        "config_path": _display_path(cfg_path),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "code_commit": commit,
        "code_dirty_tracked": bool(dirty),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": cfg["args"].get("seed"),
    }


def _class_inputs(cls_dir: Path, cls: str, data_root: Path, size: int):
    """Verify and load one class with complete per-image integrity metadata."""
    test_root = data_root / cls / "test"
    gt_root = data_root / cls / "ground_truth"
    if not test_root.is_dir():
        raise FileNotFoundError(test_root)

    expected: dict[tuple[str, str], tuple[Path, Path]] = {}
    for defect_dir in sorted(p for p in test_root.iterdir() if p.is_dir()):
        defect = defect_dir.name
        images = sorted(
            p for p in defect_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        )
        for img in images:
            expected[(defect, img.stem)] = (img, cls_dir / "test" / defect / f"{img.stem}.npy")

    actual = {
        (p.parent.name, p.stem): p
        for p in cls_dir.glob("test/*/*.npy")
        if p.is_file()
    }
    missing_maps = sorted(set(expected) - set(actual))
    extra_maps = sorted(set(actual) - set(expected))
    if missing_maps or extra_maps:
        raise ValueError(
            f"MPDD input mismatch for {cls}: "
            f"missing_maps={len(missing_maps)}, extra_maps={len(extra_maps)}"
        )

    def sort_key(item):
        (defect, stem), _ = item
        return defect, stem

    s_list, y_list, samples = [], [], []
    map_shapes, mask_shapes = set(), set()
    for (defect, stem), (image_path, map_path) in sorted(expected.items(), key=sort_key):
        arr = np.load(map_path)
        if arr.ndim != 2:
            raise ValueError(f"Map must be 2-D: {map_path} has shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite map values: {map_path}")
        map_shapes.add(tuple(int(x) for x in arr.shape))

        mask_path = None
        mask_sha = None
        mask_shape = None
        mask_px = 0
        if defect == "good":
            mask = np.zeros((size, size), bool)
            mask_status = "good_no_mask"
        else:
            mask_path = gt_root / defect / f"{stem}_mask.png"
            if not mask_path.exists():
                raise FileNotFoundError(mask_path)
            original_mask = np.asarray(Image.open(mask_path).convert("L"))
            mask_shapes.add(tuple(int(x) for x in original_mask.shape))
            mask_shape = [int(x) for x in original_mask.shape]
            mask = _read_mask(mask_path, size)
            mask_px = int(mask.sum())
            mask_sha = _sha256(mask_path)
            mask_status = "empty_mask" if mask_px == 0 else "with_mask"

        s = _resize_map(arr, size)
        s_list.append(s)
        y_list.append(mask)
        samples.append(
            {
                "id": f"{cls}/{defect}/{stem}",
                "map": _display_path(map_path),
                "map_sha256": _sha256(map_path),
                "map_shape": [int(x) for x in arr.shape],
                "mask": _display_path(mask_path) if mask_path is not None else None,
                "mask_sha256": mask_sha,
                "mask_shape": mask_shape,
                "mask_px": mask_px,
                "mask_status": mask_status,
            }
        )

    if not samples:
        raise ValueError(f"No evaluable images for class {cls}")

    basis = "\n".join(
        f"{s['id']}|{s['map_sha256']}|{s['mask_sha256'] or ''}" for s in samples
    )
    integrity = {
        "n_images": len(samples),
        "n_expected_maps": len(expected),
        "n_actual_maps": len(actual),
        "missing_maps": len(missing_maps),
        "extra_maps": len(extra_maps),
        "missing_masks": 0,
        "map_shapes": [list(x) for x in sorted(map_shapes)],
        "mask_shapes": [list(x) for x in sorted(mask_shapes)],
        "mask_status": {
            "with_mask": sum(s["mask_status"] == "with_mask" for s in samples),
            "good_no_mask": sum(s["mask_status"] == "good_no_mask" for s in samples),
            "empty_mask": sum(s["mask_status"] == "empty_mask" for s in samples),
        },
        "input_manifest_sha256": hashlib.sha256(basis.encode("utf-8")).hexdigest(),
        "samples": samples,
    }
    return np.stack(s_list), np.stack(y_list), integrity


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/audit_oracle_mpdd_anomalydino.json")
    ap.add_argument(
        "--out",
        default=None,
        help="Output JSON; defaults to runs/audit/reproduced/oracle_mpdd_anomalydino.json",
    )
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

    if size % block:
        raise ValueError(f"resolution {size} is not divisible by block {block}")

    out_path = (
        Path(args.out).expanduser().resolve()
        if args.out
        else _resolve("runs/audit/reproduced/oracle_mpdd_anomalydino.json")
    )
    archived_path = _resolve(ARCHIVED_OUTPUT).resolve()
    if out_path == archived_path:
        print(
            "Refusing to overwrite archived evidence "
            f"{archived_path}. Pass --out with a new path.",
            file=sys.stderr,
        )
        return 2

    maps_classes = sorted(p.name for p in maps_root.iterdir() if p.is_dir())
    data_classes = sorted(p.name for p in data_root.iterdir() if p.is_dir())
    if maps_classes != data_classes:
        raise ValueError(
            "Class sets differ between saved maps and MPDD data: "
            f"maps={maps_classes}, data={data_classes}"
        )

    report = {}
    all_rows = []
    integrity = {}
    for cls in maps_classes:
        cls_dir = maps_root / cls
        s, y, integ = _class_inputs(cls_dir, cls, data_root, size)
        integrity[cls] = integ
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
            "metric_source": "src/audit_oracle.py (vendored from audit package 2026-12-14; size-bin Gap aggregation fixed 2026-12-15)",
            "evaluation_role": "Retrospective diagnostic upper bound; not a predictor; no test-set tuning",
            "input_integrity": "complete test-image/map/mask correspondence checked per class; sample IDs, shapes and SHA-256 digests recorded in integrity",
        },
        "integrity": integrity,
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
    print("INTEGRITY", {c: integ["n_images"] for c, integ in integrity.items()})
    print("MACRO base", {k: round(v, 3) for k, v in macro_base.items()})
    print("MACRO oracle", {k: round(v, 3) for k, v in macro_oracle.items()})
    print("MACRO delta", {k: round(v, 3) for k, v in summary["macro_delta"].items()})
    print("saved", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
