#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
R="$PWD"; P="$R/transfer27"; cat=$1; w="$P/runs/$cat"
dst=$(realpath -m "$2")
mkdir -p "$dst"/logs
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
cp "$w/logs/"*.log "$dst/logs/"
cp "$R/logs/$cat.log" "$dst/logs/pipeline.log"
cp release_check.py "$dst/"
python -B "$R/export_npz.py" "$dst" "$cat"
python -B "$dst/release_check.py" | tee "$dst/logs/score_reduction.log"
