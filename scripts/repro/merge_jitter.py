"""Merge the jitter control into the ablation records.

The jitter arm is run separately (one arm, 8 classes, seeds 0-1) because it
only needs to be compared with the v7/v7shrink rows that already exist for the
same (class, seed) cells; running all three arms again would double the cost
for numbers we already have.

After this runs, `runs/abl2/seed{s}.json` holds three arms for each seed and
`report_summary.py` can pair v7jitter against v7 without any change.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEEP = ("v7", "v7shrink")


def main(seeds=(0, 1)):
    for s in seeds:
        abl = json.loads((ROOT / f"runs/abl/seed{s}.json").read_text(encoding="utf-8"))
        jit_path = ROOT / f"runs/abl2/seed{s}.json"
        if not jit_path.exists():
            print(f"seed {s}: jitter file missing, skipped")
            continue
        jit = json.loads(jit_path.read_text(encoding="utf-8"))
        rows = [r for r in abl["rows"] if r["arm"] in KEEP]
        rows += [r for r in jit["rows"] if r["arm"] == "v7jitter"]
        out = {"args": {**abl.get("args", {}), "merged": "abl+v7jitter"},
               "rows": rows}
        jit_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        arms = sorted({r["arm"] for r in rows})
        print(f"seed {s}: merged rows={len(rows)} arms={arms} -> {jit_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main(tuple(int(a) for a in sys.argv[1:]) or (0, 1))
