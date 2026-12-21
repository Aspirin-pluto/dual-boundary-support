export PYTHONPATH="$PWD:$PWD/code:$PWD/../libs:$PWD/../bundle3/context3/code:$PWD/../bundle3/externalfit/code:$PWD/../bundle3/match_audit3:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1
