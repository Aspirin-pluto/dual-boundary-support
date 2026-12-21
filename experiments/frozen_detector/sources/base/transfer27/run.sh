#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
R="$PWD";P="$R/transfer27"
sha256sum --quiet -c transfer27/plan.lock
cd masked8
source pool11/env11.sh
sha256sum --quiet -c freeze12/final.lock
export PYTHONPATH="$PWD/freeze12:$PYTHONPATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
what="$1";shift
for cat in "$@";do
 w="$P/runs/$cat"
 while [[ ! -e "$w/logs" ]];do sleep 2;done
 runit(){
 case "$what" in
  small)
  (
    cd "$w/small"
    export PYTHONPATH="$PWD/deps:$PWD/work:$R/libs:$R/appearance7/code:$R/masked8/code:$R/trusted5/code:$R/normal6/code:$R/bundle3/context3/code:$R/bundle3/externalfit/code:$R/bundle3/match_audit3:$PYTHONPATH"
    cp "$R/appearance7/code/pair.py" work/
    g++ -std=c++17 -O3 -fPIC -shared "$R/appearance7/code/paired.cpp" -o work/paired.so
    python -B -u extract_small.py
  )
  ;;
  detail) python -B -u "$w/detail/detail12.py";;
  context)
    python -B -u "$w/context.py" project ground
    while [[ ! -s "$w/large/cache/test.npy" ]];do sleep 3;done
    python -B -u "$w/context.py" selfmatch;;
  even|odd)
   if [[ "$what" == even ]];then ids=(0 2 4);else ids=(1 3);fi
   for k in "${ids[@]}";do
     while [[ ! -s "$w/large/cache/$k.npy" ]];do sleep 2;done
     python -B -u "$w/lpca/run.py" --wait "$k"
   done;;
  score)
    for k in large detail small context even odd;do
      while [[ ! -e "$w/logs/$k.ok" ]];do sleep 3;done
    done
    python -B "$w/lpca/verify.py"
    export PYTHONPATH="$P:$R/rev27/bounds:$PYTHONPATH:$R/rev27/tool"
    (cd "$R";sha256sum --quiet -c transfer27/analysis.lock)
    python -B -u "$P/forward.py" "$cat"
    python -B -u "$w/readout.py"
    python -B -u "$P/reconcile.py" "$cat";;
  *) exit 2;;
 esac
 }
 if [[ ! -e "$w/logs/$what.ok" ]];then
  echo "$(date +%T) $cat $what start"
  runit >"$w/logs/$what.log" 2>&1
  touch "$w/logs/$what.ok"
  echo "$(date +%T) $cat $what done"
 fi
done
