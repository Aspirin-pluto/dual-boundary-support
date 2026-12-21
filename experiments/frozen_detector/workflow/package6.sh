#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
R="$PWD"; P="$R/transfer27"; cat=$1; w="$P/runs/$cat"
dst=$(realpath -m "$2")
mkdir -p "$dst"/{workflow,logs}
sha256sum --quiet -c transfer27/{plan,design,analysis}.lock
sha256sum --quiet -c workflow.sha256
cd masked8
source pool11/env11.sh
sha256sum --quiet -c freeze12/final.lock
export PYTHONPATH="$P:$R/rev27/bounds:$PWD/freeze12:$PYTHONPATH:$R/rev27/tool"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1
python -B -u "$R/compact6.py" "$cat" "$dst/summary.npz" |tee "$dst/logs/second_render.log"
cd "$R"
cp "$w/large/cache"/{software.json,checks.json} "$w/small/out/small_log.json" "$dst/"
cp "$P/data/$cat"/{manifest.json,selected.sha256} "$P/results/$cat"/{score_seal.json,seal.json} "$P/results/$cat.csv.gz" "$dst/"
cp "$w/logs/"*.log "$R/run6.log" "$dst/logs/"
cp release_check.py "$dst/"
cp README_release.md "$dst/README.md"
cp export_npz.py prepare.py large6.py cache_base.py bootstrap.py run6.sh score6.sh read6.py compact6.py package6.sh workflow.sha256 "$dst/workflow/"
cp masked8/freeze12/frozen12.py transfer27/forward.py "$dst/workflow/"
cp "$w/readout.py" "$dst/workflow/archived_readout.py"
cp "$R/transfer27/runs/$cat/large/extract.py" "$dst/workflow/archived_extract.py"
(cd "$dst/workflow";sha256sum --quiet -c workflow.sha256)
python -B "$dst/workflow/export_npz.py" "$dst" "$cat"
python -B "$dst/release_check.py" | tee "$dst/logs/score_reduction.log"
python -B - "$dst" <<'PY'
from pathlib import Path
import sys,hashlib
r=Path(sys.argv[1]);cwd=Path.cwd().as_posix()
for f in (r/'logs').glob('*.log'):
 s=f.read_text()
 if cwd in s:f.write_text(s.replace(cwd,'.'))
h=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
(r/'SHA256SUMS').write_text(''.join(h(f)+'  '+f.relative_to(r).as_posix()+'\n' for f in sorted(r.rglob('*')) if f.is_file() and f.name!='SHA256SUMS'))
PY
(cd "$dst";sha256sum --quiet -c SHA256SUMS)
