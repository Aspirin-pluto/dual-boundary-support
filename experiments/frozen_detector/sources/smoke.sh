#!/bin/bash
# Validate the source-only assembly and module resolution. No RGB image enters this test.
set -eo pipefail
S=$(cd "$(dirname "$0")" && pwd)
F=$(dirname "$S")
v=$(realpath "${1:?Path to local vendor tree}")
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH='' HF_HUB_OFFLINE=1
python -B "$S/assemble.py" "$v" "$T/live"
cp -a "$F/workflow" "$T/work"
cd "$T/work"
R="$PWD"; P="$R/transfer27"
python -B bootstrap.py "$T/live"
sha256sum --quiet -c workflow.sha256 orchestration.sha256
sha256sum --quiet -c transfer27/{plan,design,analysis}.lock
(cd external12/lpca;sha256sum --quiet -c source.lock)
python -B - <<'PY'
from pathlib import Path
import json
d=Path('transfer27/data/audiojack');d.mkdir()
(d/'manifest.json').write_text(json.dumps(dict(category='audiojack',support=[str(i) for i in range(5)],test=[dict(file=str(i+5)) for i in range(64)])))
PY
python -B transfer27/stage.py audiojack > /dev/null
w="$P/runs/audiojack"
cmp "$w/readout.py" archived_readout.py
cmp "$w/large/extract.py" archived_extract.py
cmp "$P/forward.py" archived_forward.py
cmp "$R/masked8/freeze12/frozen12.py" frozen12.py
cd masked8
source pool11/env11.sh
sha256sum --quiet -c freeze12/final.lock
export PYTHONPATH="$P:$R/rev27/bounds:$PWD/freeze12:$PYTHONPATH:$R/rev27/tool"
python -B - <<'PY'
from forward import runmod
m=runmod('audiojack')
assert m.N==64
import predict,centres,no_ring,block10,region,reliability,ring
print('PASS detector, staged predictor, context and local-evidence modules')
PY
cd "$w/small"
export PYTHONPATH="$PWD/deps:$PWD/work:$R/libs:$R/appearance7/code:$R/masked8/code:$R/trusted5/code:$R/normal6/code:$R/bundle3/context3/code:$R/bundle3/externalfit/code:$R/bundle3/match_audit3:$PYTHONPATH"
cp "$R/appearance7/code/pair.py" work/
g++ -std=c++17 -O3 -fPIC -shared "$R/appearance7/code/paired.cpp" -o work/paired.so
python -B - <<'PY'
import openvino,cv2,phase,tokens,spec,core,pair,cover,appearance
print('PASS small model modules and compiled pair code')
PY
cd "$R"
sha256sum trusted5/code/saddle.so transfer27/runs/audiojack/small/work/paired.so
echo 'PASS release locks, portable locks, ordinal staging, module imports and source equality'
