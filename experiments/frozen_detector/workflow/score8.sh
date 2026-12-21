#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
R="$PWD"; P="$R/transfer27"; cat=$1; w="$P/runs/$cat"
sha256sum --quiet -c transfer27/{plan,design,analysis}.lock
cd masked8
source pool11/env11.sh
sha256sum --quiet -c freeze12/final.lock
export PYTHONPATH="$P:$R/rev27/bounds:$PWD/freeze12:$PYTHONPATH:$R/rev27/tool"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1
for k in large detail small context lpca{0..4};do test -e "$w/logs/$k.ok";done
python -B "$R/extra8.py" "$w/lpca" verify > "$w/logs/verify_lpca.log" 2>&1
if [[ ! -e "$P/results/$cat/seal.json" ]];then
   python -B -u "$P/forward.py" "$cat" > "$w/logs/forecast.log" 2>&1
fi
if [[ ! -e "$P/results/$cat/score_seal.json" ]];then
    python -B -u "$R/read6.py" "$cat" > "$w/logs/read6.log" 2>&1
fi
echo "$(date +%T) score complete $cat"
