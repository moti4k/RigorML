#!/usr/bin/env bash
# Run from the repository root with a new output directory.
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
trial="$(dirname "$0")/trial.py"
root="$3"
python "$trial" prepare "$1" "$root"
python "$trial" panels "$2" "$root"
for arm in plain core expanded web ranked read; do
    python "$trial" predict "$root/inputs" "$root/$arm.panel" "$root/$arm.json"
    echo "Frozen predictions for $arm"
done
python "$trial" freeze "$root"
python "$trial" grade "$root" "$2" > "$root/scores.json"
