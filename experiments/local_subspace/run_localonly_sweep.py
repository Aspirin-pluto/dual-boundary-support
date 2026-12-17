"""Run the alpha=1 local-only endpoint for the final GLSF configuration.

This is a deterministic driver around local_subspace_fusion_probe.py; it reads
the frozen 1-shot support rows from READY.json and runs all classes for seeds
42, 0, 1. Existing output JSONs are skipped so the job is resumable.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "local_subspace_localonly_lreg448_seeds.json"
PROBE = REPO / "experiments" / "local_subspace" / "local_subspace_fusion_probe.py"


def main() -> int:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    args = cfg["args"]
    WS = Path(
        os.environ.get(
            "GLSF_WORKSPACE",
            Path.home() / "Documents" / "deepseek-harness" / "default-workspace",
        )
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(REPO / "data" / "tools" / "pylibs"), str(REPO / "third_party" / "SubspaceAD" / "src")]
    )
    for seed in cfg["seeds"]:
        for ds_key, ds in cfg["datasets"].items():
            ready_path = WS / ds["ready"]
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
            for cat in sorted(ready["categories"].keys()):
                out = REPO / cfg["output_template"].format(
                    seed=seed, prefix=ds["prefix"], category=cat
                )
                if out.exists():
                    print(f"skip {out.relative_to(REPO)}", flush=True)
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                log = REPO / "runs" / "local_subspace" / (
                    f"localonly_lreg448_seed{seed}_{ds['prefix']}_{cat}.log"
                )
                ref = ready["categories"][cat]["support"]
                cmd = [
                    sys.executable,
                    str(PROBE),
                    "--dataset", "mvtec_ad" if ds_key == "mvtec_ad" else "visa",
                    "--data-root", ds["data_root"],
                    "--category", cat,
                    "--ref", ref,
                    "--model-ckpt", cfg["model_ckpt"],
                    "--image-res", str(args["image_res"]),
                    f"--layers={args['layers']}",
                    "--aug-count", str(args["aug_count"]),
                    "--aug-list", *args["aug_list"],
                    "--seed", str(seed),
                    "--k", str(args["k"]),
                    "--tau", str(args["tau"]),
                    "--min-cluster", str(args["min_cluster"]),
                    "--batch-size", str(args["batch_size"]),
                    "--alphas", "1.0",
                    "--combine", args["combine"],
                    "--out", str(out),
                ]
                print(f"run seed={seed} {ds_key}/{cat}", flush=True)
                with log.open("w", encoding="utf-8") as fh:
                    proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT)
                if proc.returncode != 0:
                    print(f"FAIL seed={seed} {ds_key}/{cat} exit={proc.returncode}", flush=True)
                    return proc.returncode
                print(f"done seed={seed} {ds_key}/{cat}", flush=True)
    print("ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
