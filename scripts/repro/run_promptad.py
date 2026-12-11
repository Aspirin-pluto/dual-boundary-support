"""Run PromptAD (official code + official e32 CLIP weights) on MPDD / LOCO, 1-shot.

Why this exists: PromptAD reports MPDD / LOCO only at image level in its paper, and its
released code ships mvtec/visa loaders only.  The two datasets were registered through
`_promptad/repo/datasets/custom.py`; this driver just loops the official training scripts
so every filled cell is "official code + official weights", not a re-implementation.

Outputs: `_promptad/repo/result/<dataset>/<class>/<task>/result.csv` and per-run logs in
`runs/promptad/`.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[2]
PROMPTAD = REPO / "_promptad" / "repo"
CKPT = REPO / "data" / "tools" / "clip_vitb16plus240_e32.pt"
PYLIBS = REPO / "data" / "tools" / "pylibs"

CLASSES = {
    "mpdd": ["bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes"],
    "loco": ["breakfast_box", "juice_bottle", "pushpins", "screw_bag", "splicing_connectors"],
}
SCRIPTS = {"cls": "train_cls.py", "seg": "train_seg.py"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["mpdd", "loco"])
    ap.add_argument("--tasks", nargs="+", default=["cls", "seg"])
    ap.add_argument("--only-class", default=None)
    args = ap.parse_args()

    if not CKPT.exists():
        print(f"missing weights: {CKPT}", file=sys.stderr)
        return 2
    env = os.environ.copy()
    env["PROMPTAD_CKPT"] = str(CKPT)
    env["PYTHONPATH"] = str(PYLIBS) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"

    logdir = REPO / "runs" / "promptad"
    logdir.mkdir(parents=True, exist_ok=True)
    fails = []
    for ds in args.datasets:
        classes = [args.only_class] if args.only_class else CLASSES[ds]
        for cls in classes:
            for task in args.tasks:
                if ds == "loco" and task == "seg":
                    continue  # logical anomalies have no masks; pixel is structural-only
                cmd = [sys.executable, SCRIPTS[task], "--dataset", ds, "--class_name", cls,
                       "--k-shot", "1", "--gpu-id", "0"]
                if task == "seg":
                    cmd += ["--cal-pro", "True"]
                logpath = logdir / f"{ds}_{cls}_{task}.log"
                print("RUN", " ".join(cmd), flush=True)
                with open(logpath, "w", encoding="utf-8") as log:
                    rc = subprocess.call(cmd, cwd=PROMPTAD, env=env, stdout=log, stderr=subprocess.STDOUT)
                print("  rc", rc, logpath.name, flush=True)
                if rc != 0:
                    fails.append((ds, cls, task, rc))
    if fails:
        print("FAILURES", fails, flush=True)
        return 1
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
