"""Run the official SubspaceAD 1-shot baseline on our copy of MVTec-AD.

Wraps third_party/SubspaceAD/main.py because three environment fixes are needed
on this machine (all recorded in docs/BASELINE_OFFICIAL.md):

    * extra libs live in third_party/pylibs (pip cannot unpack in the sandbox),
    * transformers is pinned to 4.46.3 / tokenizers 0.20.3 / hf-hub 0.26.2,
    * DBS_RUN_NAME shortens the output folder so the path stays under MAX_PATH.

    python scripts/repro/run_subspacead.py --data data/mvtec_ad --k 1 --res 672

Result: runs/baselines/subspacead_1shot_<stamp>.csv (the official benchmark CSV).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SA = ROOT / "third_party" / "SubspaceAD"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/mvtec_ad")
    ap.add_argument("--dataset", default=None,
                    help="official --dataset_name; inferred from --data when omitted")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--res", type=int, default=672)
    ap.add_argument("--model", default="data/tools/dinov2-small", help="HF id or local weights dir")
    ap.add_argument("--cats", nargs="*", default=None)
    ap.add_argument("--layers", default="-12,-13,-14,-15,-16,-17,-18",
                    help="negative hidden-state indices; the default band is for ViT-L, "
                         "a 12-block ViT needs a shallower band such as -2..-8")
    ap.add_argument("--tag", default="")
    ap.add_argument("--aug-count", type=int, default=0,
                    help="extra augmented copies per reference image (official --aug_count)")
    ap.add_argument("--aug-list", nargs="*", default=None,
                    help="subset of hflip vflip rotate color_jitter affine")
    ap.add_argument("--bg-mask", default=None, choices=["dino_saliency", "pca_normality"],
                    help="official --bg_mask_method: suppress background before scoring")
    ap.add_argument("--img-agg", default=None, choices=["max", "mean", "p99", "mtop5", "mtop1p"],
                    help="official --img_score_agg (default in code: mtop1p)")
    ap.add_argument("--drop-k", type=int, default=None,
                    help="official --drop_k: drop the first k principal components")
    a = ap.parse_args(argv)

    pylibs = ROOT / "third_party" / "pylibs"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(pylibs), str(SA / "src")])
    env["HF_HUB_OFFLINE"] = "1"
    env["DBS_RUN_NAME"] = f"sa_k{a.k}_{a.res}{a.tag}"
    outdir = ROOT / ".tmp" / "sa" / f"k{a.k}_{a.res}"
    outdir.mkdir(parents=True, exist_ok=True)

    args = [
        "--dataset_name", a.dataset or ("visa" if "visa" in a.data.lower() else "mvtec_ad"),
        "--dataset_path", str((ROOT / a.data).resolve()),
        "--k_shot", str(a.k),
        "--image_res", str(a.res),
        "--model_ckpt", str((ROOT / a.model).resolve()) if (ROOT / a.model).exists() else a.model,
        "--batch_size", "4",
        f"--layers={a.layers}",
        "--outdir", str(outdir),
    ]
    if a.cats:
        args += ["--categories", *a.cats]
    if a.aug_count:
        args += ["--aug_count", str(a.aug_count),
                 "--aug_list", *(a.aug_list or ["hflip", "vflip", "rotate", "color_jitter", "affine"])]
    if a.bg_mask:
        args += ["--bg_mask_method", a.bg_mask]
    if a.img_agg:
        args += ["--img_score_agg", a.img_agg]
    if a.drop_k is not None:
        args += ["--drop_k", str(a.drop_k)]
    # numpy>=2.4 dropped np.trapz, which SubspaceAD uses for PRO; alias it first.
    bootstrap = "\n".join([
        "import sys, runpy, numpy as np",
        "if not hasattr(np, 'trapz'):",
        "    np.trapz = np.trapezoid",  # removed in numpy 2.4, used by SubspaceAD's PRO
        "sys.argv = ['main.py'] + sys.argv[1:]",
        "runpy.run_path('main.py', run_name='__main__')",
    ])
    cmd = [sys.executable, "-c", bootstrap, *args]
    print("[run]", "main.py", " ".join(args))
    t0 = time.time()
    subprocess.run(cmd, cwd=SA, env=env, check=False)

    bench = outdir / env["DBS_RUN_NAME"] / "benchmark_results.csv"
    dest = ROOT / "runs" / "baselines"
    dest.mkdir(parents=True, exist_ok=True)
    if bench.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        target = dest / f"subspacead_{a.k}shot_res{a.res}{a.tag}_{stamp}.csv"
        shutil.copyfile(bench, target)
        print(f"[ok] {target} ({time.time()-t0:.0f}s)")
        return 0
    print(f"[fail] no benchmark csv at {bench} ({time.time()-t0:.0f}s)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
