#!/bin/bash
set -eo pipefail
src=$(realpath "$1")
cd "$(dirname "$0")"
R="$PWD"; P="$R/transfer27"; cat=$(basename "$src");w="$P/runs/$cat"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 T_THREADS=1 HF_HUB_OFFLINE=1 OMP_WAIT_POLICY=PASSIVE
exec 9>"$R/.$cat.lock"
flock 9
sha256sum --quiet -c transfer27/{plan,design,analysis}.lock
(cd masked8;sha256sum --quiet -c freeze12/final.lock)
(cd external12/lpca;sha256sum --quiet -c source.lock)
sha256sum --quiet -c workflow.sha256
python -B prepare.py "$src"
(cd "$P/data/$cat";sha256sum --quiet -c selected.sha256)
cmp "$w/readout.py" "$R/archived_readout.py"
cmp "$w/large/extract.py" "$R/archived_extract.py"
cmp "$P/forward.py" "$R/archived_forward.py"
echo "$(date +%T) feature start $cat"
function large(){
   if [[ ! -f "$w/logs/large.ok" ]];then
      python -B -u large6.py "$cat" "${LARGE_WORKERS:-6}" > "$w/logs/large.log" 2>&1
      (cd "$w/large"; python -B verify_cache.py) > "$w/logs/large_check.log" 2>&1
      touch "$w/logs/large.ok"
   fi
}
function lpca(){
    for k in "$@";do
      while [[ ! -s "$w/large/cache/$k.npy" ]];do sleep 1;done
      (
       while true; do
         for slot in 0 1 2;do
           exec 8>"$R/.lpca-slot-$slot.lock"
           if flock -n 8;then break 2;fi
           exec 8>&-
         done
         sleep 1
       done
       python -B -u "$R/extra8.py" "$w/lpca" "$k"
      ) >"$w/logs/lpca$k.log" 2>&1
      touch "$w/logs/lpca$k.ok"
    done
}
large & pid1=$!
( bash "$P/run.sh" detail "$cat"; bash "$P/run.sh" context "$cat" ) & pid2=$!
bash "$P/run.sh" small "$cat" & pid3=$!
lpca 0 3 & pid4=$!
lpca 1 4 & pid5=$!
lpca 2 & pid6=$!
for i in "$pid1" "$pid2" "$pid3" "$pid4" "$pid5" "$pid6";do wait "$i";done
echo "$(date +%T) feature complete $cat"
bash "$R/score8.sh" "$cat"
