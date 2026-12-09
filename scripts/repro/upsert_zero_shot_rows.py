"""Upsert zero-shot rows read from AnomalyVFM (CVPR 2026) Table 1.

Source: data/pdf/anomalyvfm.pdf, p.5, "Image-level (AUROC, max-F1)" / "Pixel-level" blocks.
Only the AUROC half of each pair is taken; max-F1 is not stored in this CSV.
"""

import csv
from pathlib import Path

CSV = Path(__file__).resolve().parents[2] / "docs" / "leaderboard.csv"
SRC = ("https://www.openaccess.thecvf.com/content/CVPR2026/papers/"
       "Fucka_AnomalyVFM_--_Transforming_Vision_Foundation_Models_into_Zero-Shot_"
       "Anomaly_Detectors_CVPR_2026_paper.pdf")
LOC = "AnomalyVFM CVPR26 Table 1 (zero-shot), p.5; AUROC value of each (AUROC, max-F1) pair"

NEW = [
    # method, venue, year, mvtec_i, visa_i, btad_i, mpdd_i, btad_p, mpdd_p
    ("AnomalyCLIP", "ICLR", "2024", "91.6", "82.0", "88.2", "77.5", "94.2", "96.5"),
    ("AdaCLIP", "ECCV", "2024", None, None, "88.6", "76.0", "92.1", "96.1"),
    ("AACLIP", "CVPR", "2025", "90.5", "84.6", "94.8", "75.1", "97.3", "96.7"),
    ("Bayes-PFL", "CVPR", "2025", "92.3", "87.0", "93.2", "81.2", "93.9", "97.8"),
    ("FAPrompt", "ICCV", "2025", "91.1", "82.8", "90.7", "76.6", "95.8", "95.5"),
]

UPDATE = {
    "AnomalyCLIP": {"btad_i_auroc": "88.2", "mpdd_i_auroc": "77.5",
                    "btad_p_auroc": "94.2", "mpdd_p_auroc": "96.5"},
    "AnomalyVFM": {"btad_i_auroc": "96.0", "mpdd_i_auroc": "85.5",
                   "btad_p_auroc": "92.3", "mpdd_p_auroc": "97.0"},
    "WinCLIP": {"btad_i_auroc": "68.2", "mpdd_i_auroc": "61.4",
                "btad_p_auroc": "92.1", "mpdd_p_auroc": "96.1"},
}


def main() -> int:
    rows = list(csv.DictReader(CSV.open(encoding="utf-8-sig")))
    fields = list(rows[0].keys())

    for method, venue, year, mi, vi, bi, mpdd, bp, pp in NEW:
        if any(r["method"] == method and r["track"] == "zero" for r in rows):
            continue
        r = {k: "" for k in fields}
        r.update({"method": method, "venue": venue, "year": year, "track": "zero",
                  "backbone": "CLIP ViT-L/14", "shot": "0",
                  "mvtec_i_auroc": mi or "", "visa_i_auroc": vi or "",
                  "btad_i_auroc": bi, "mpdd_i_auroc": mpdd,
                  "btad_p_auroc": bp, "mpdd_p_auroc": pp,
                  "source_url": SRC, "source_locator": LOC,
                  "numbers_official": "primary", "verified": "true",
                  "note": "read from AnomalyVFM CVPR26 Table 1"})
        rows.append(r)

    for r in rows:
        if r["method"] in UPDATE and r["track"] == "zero":
            r.update({k: v for k, v in UPDATE[r["method"]].items() if not r.get(k)})
            r["source_url"] = r["source_url"] or SRC
            if "AnomalyVFM" in LOC:
                r["note"] = (r["note"] + "; BTAD/MPDD from same table").strip("; ")

    with CSV.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print("rows", len(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
