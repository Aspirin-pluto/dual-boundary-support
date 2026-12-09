"""Upsert verified rows into docs/leaderboard.csv.

Rows are keyed by (method, venue, year, track, shot).  The file is rewritten in
a canonical column order so earlier header drift (a trailing empty column) heals
itself instead of accumulating.

    python scripts/repro/leaderboard_upsert.py --rows data/leaderboard/batch_subspacead.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

COLUMNS = [
    "method", "venue", "year", "track", "backbone", "shot",
    "mvtec_i_auroc", "mvtec_p_auroc", "mvtec_aupro",
    "visa_i_auroc", "visa_p_auroc", "visa_aupro",
    "btad_i_auroc", "btad_p_auroc", "mpdd_i_auroc", "mpdd_p_auroc",
    "source_url", "source_locator", "code_url", "numbers_official", "verified", "note",
]
KEY = ("method", "venue", "year", "track", "shot")


def read_rows(path: Path) -> dict[tuple, dict]:
    out: dict[tuple, dict] = {}
    with path.open(encoding="utf-8", newline="") as fh:
        for raw in csv.DictReader(fh):
            row = {k: (v or "").strip() for k, v in raw.items() if k and k.strip()}
            if not row.get("method"):
                continue
            key = tuple(row.get(c, "") for c in KEY)
            out[key] = {c: row.get(c, "") for c in COLUMNS}
    return out


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="docs/leaderboard.csv")
    ap.add_argument("--rows", required=True)
    a = ap.parse_args(argv)

    path = Path(a.csv)
    rows = read_rows(path) if path.exists() else {}
    before = len(rows)

    incoming = json.loads(Path(a.rows).read_text(encoding="utf-8"))
    changed = []
    for item in incoming:
        row = {c: "" for c in COLUMNS}
        row.update({k: str(v) for k, v in item.items() if k in COLUMNS})
        key = tuple(row[c] for c in KEY)
        if rows.get(key) != row:
            changed.append(f"{'update' if key in rows else 'add'}: {row['method']} ({row['track']}/{row['shot']})")
        if key in rows:
            # merge: non-empty incoming cells win, empty ones keep the stored value
            merged = dict(rows[key])
            for c in COLUMNS:
                if row[c]:
                    merged[c] = row[c]
            rows[key] = merged
        else:
            rows[key] = row

    ordered = sorted(rows.values(), key=lambda r: (r["track"], r["year"], r["method"]))
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(ordered)

    print(f"rows: {before} -> {len(ordered)}")
    for line in changed:
        print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
