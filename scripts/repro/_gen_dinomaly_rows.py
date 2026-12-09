"""One-off: rows from Dinomaly CVPR25 Table A13 (multi-class UAD: MPDD + BTAD)."""

import json
from pathlib import Path

SRC = "https://arxiv.org/pdf/2405.14325"
LOC = "Table A13 (p.18), multi-class UAD section"

DATA = {
    "RD4AD":    ("CVPR", "2022", "https://github.com/hq-deng/RD4AD",   ("90.3", "98.3", "95.2"), ("94.1", "98.0", "79.9")),
    "SimpleNet": ("CVPR", "2023", "https://github.com/DonaldRR/SimpleNet", ("90.6", "97.1", "90.0"), ("94.0", "96.2", "69.6")),
    "DeSTSeg":  ("CVPR", "2023", "https://github.com/StevenLau98/DeSTSeg", ("92.6", "90.8", "78.3"), ("93.5", "94.8", "72.9")),
    "UniAD":    ("CVPR", "2022", "https://github.com/zhangtao-vip/UniAD", ("80.1", "95.4", "83.8"), ("94.5", "97.4", "78.9")),
    "DiAD":     ("AAAI", "2024", "https://github.com/lewandofskee/DiAD", ("85.8", "91.4", "66.1"), ("90.2", "91.9", "70.3")),
    "ViTAD":    ("arXiv", "2024", "https://github.com/zhangzilongc/ViTAD", ("87.4", "97.8", "95.3"), ("94.0", "97.6", "72.8")),
    "MambaAD":  ("NeurIPS", "2024", "https://github.com/lewandofskee/MambaAD", ("89.2", "97.7", "92.8"), ("92.9", "97.6", "77.3")),
    "Dinomaly": ("CVPR", "2025", "https://github.com/guoyang97/Dinomaly", ("97.2", "99.1", "96.6"), ("95.4", "97.8", "76.5")),
}

rows = []
for method, (venue, year, code, mpdd, btad) in DATA.items():
    rows.append({
        "method": method, "venue": venue, "year": year,
        "track": "full-muad", "backbone": "ViT/WRN (see paper)", "shot": "all",
        "mpdd_i_auroc": mpdd[0], "mpdd_p_auroc": mpdd[1],
        "btad_i_auroc": btad[0], "btad_p_auroc": btad[1],
        "source_url": SRC, "source_locator": LOC, "code_url": code,
        "numbers_official": "paper-table", "verified": "true",
        "note": (
            "multi-class unified (MUAD) setting; "
            f"MPDD AUPRO {mpdd[2]}, BTAD AUPRO {btad[2]}; not comparable to class-separated rows"
        ),
    })

out = Path("data/leaderboard/batch_dinomaly_mpdd_btad.json")
out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
print("rows", len(rows))
