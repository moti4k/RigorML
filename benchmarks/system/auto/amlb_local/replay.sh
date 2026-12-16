#!/usr/bin/env bash
# Run with a fresh work directory outside both checkouts. Source trees remain unchanged.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../../../.." && pwd)"
amlb="$(cd "${1:?Pass the pinned AMLB checkout}" && pwd)"
mkdir "${2:?Pass a new experiment directory}"
work="$(cd "$2" && pwd)"
cp -R "$here" "$work/profile"
export PYTHONPATH="$repo:$work/profile" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$amlb"
run_panel() {
    python runbenchmark.py RigorPanel "$1" rigor120 -i "$work/input" -o "$work/$2" \
      -u "$work/profile" -Xseed="$3" "${@:4}"
}
run_panel rigor10 constant 5151
for f in {0..9}; do
    run_panel rigor10 increment "$((5151+f))" -f "$f"
done
for f in {0..9}; do
    run_panel rigor3 larger "$((5151+f))" -f "$f"
done
cd "$repo"
python -m benchmarks.system.auto.amlb_local.audit "$work/constant" "$work/increment" \
    "$work/results.json" --transfer "$work/larger"
# Exploratory comparison uses the same held outcomes. No new decisions depend on them.
cd "$amlb"
for f in {0..9}; do
    for study in rigor10 rigor3; do
        python runbenchmark.py RigorAblate "$study" rigor120 -i "$work/input" \
          -o "$work/drop-$study" -u "$work/profile" -Xseed="$((5151+f))" -f "$f"
    done
done
cd "$repo"
python -m benchmarks.system.auto.amlb_local.ablate "$work/drop-rigor10" "$work/drop-rigor3" \
    "$work/results.json" "$work/ablation.json"
