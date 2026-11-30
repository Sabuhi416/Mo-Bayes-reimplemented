#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
export OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mobayes-mpl"
for program in reproduce check_engine dialogue external analyze; do
  python "research/evidence/$program.py"
done
