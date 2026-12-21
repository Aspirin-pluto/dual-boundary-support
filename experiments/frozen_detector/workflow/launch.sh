#!/bin/bash
# Use a clean R9/full/work and the verified original R4/live dependency tree.
set -eo pipefail
cd "$(dirname "$0")"
here="$PWD"
mkdir -p ../work
cp -a . ../work/
cd ../work
cp ../README.md README_release.md
python -B bootstrap.py "${1:?Supply absolute path to original R4/live}"
sha256sum --quiet -c workflow.sha256 orchestration.sha256
cd ../..
sha256sum --quiet -c DATA.sha256
cd full/work
python -B -u queue8.py | tee -a ../queue.log
python -B ../verify.py
