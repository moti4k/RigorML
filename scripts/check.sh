#!/usr/bin/env bash
# Run from a checkout or an extracted source release, with the Python environment activated.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

bash scripts/publish.sh --check
python -m superml doctor
python -m superml papers --audit
python -m superml eda demo "$work/eda" > "$work/eda.json"
receipt=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$work/eda.json")
python -m superml eda verify "$work/eda" --expect "$receipt" > "$work/verified.json"
diff -u "$work/eda.json" "$work/verified.json"
python -m benchmarks.release.field_report "$work/report.html"
python -m benchmarks.release.iteration "$work/iterations.html"
python -m benchmarks.release.ideas "$work/ideas.html"
python -m benchmarks.release.deep_eda "$work/study.html"
python -m benchmarks.release.arena "$work/arena.html"
python examples/arena/make.py "$work/arena"
python -m superml lab arena run "$work/arena/run" "$work/arena/train.csv" examples/arena/card.json --stop freeze > "$work/arena/seal.json"
decision=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["receipt"])' "$work/arena/seal.json")
python -m superml lab arena grade "$work/arena/run" "$work/arena/train.csv" --expect "$decision" > "$work/arena/grade.json"
python -m superml lab arena predict "$work/arena/run" "$work/arena/train.csv" "$work/arena/query.csv" "$work/arena/results.csv" --expect "$decision"
python -m superml ideas record examples/ideas/lessons.json --memory "$work/ideas.jsonl"
python -m superml ideas audit --memory "$work/ideas.jsonl"
python -m superml ideas rank "Numeric tabular classification" --context examples/ideas/context.json \
  --memory "$work/ideas.jsonl" --proposals examples/ideas/proposals.json --json > "$work/queue.json"
python -m superml benchmarks
python -m superml evidence --verify
python -m benchmarks.system.skill_audit
python -m superml demo "$work/demo" --isolation phases > "$work/first.json"
python -m superml demo "$work/demo" --isolation phases > "$work/resumed.json"
diff -u "$work/first.json" "$work/resumed.json"
cat "$work/first.json"
python -m superml audit "$work/demo/run"
python -m unittest discover -s benchmarks/system/tests
python -m unittest discover -s benchmarks/campaign/tests
