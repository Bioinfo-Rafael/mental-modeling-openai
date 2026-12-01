#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
judge=experiments/25_rating02_judge
analysis=experiments/26_rating_agreement
scores="$judge/results/paired/round_002"
out="$analysis/runs/round_002_text"
if [ "$#" -eq 1 ] && [ "$1" = "--new" ]; then
    mkdir -p "$judge/results/reruns"
    run=$(mktemp -d "$judge/results/reruns/round_002.XXXXXXXX")
    mkdir "$run/paired" "$run/agreement"
    cp "$scores"/{manifest.json,judge.yaml,batch_input.jsonl} "$run/paired/"
    scores="$run/paired"
    out="$run/agreement"
elif [ "$#" -ne 0 ]; then
    echo "Usage: bash $0 [--new]" >&2
    exit 2
fi
echo "Experiment 25: $scores"
echo "Experiment 26: $out"
.venv/bin/python "$judge/run.py" batch-submit --condition paired --run-dir "$scores"
.venv/bin/python - "$scores/judge_scores.csv" "$out" <<'PY'
import csv
import sys
from pathlib import Path

source, directory = map(Path, sys.argv[1:])
directory.mkdir(parents=True, exist_ok=True)
partial = directory / 'llm.csv.partial'
with source.open(encoding='utf-8-sig', newline='') as f, partial.open('w', newline='') as dest:
    writer = csv.writer(dest)
    writer.writerow(['event_id', 'criterion_id', 'gpt-6.1-sol_text_only'])
    for row in csv.DictReader(f):
        if row['input_condition'] == 'text_only':
            writer.writerow([row['event_id'], row['criterion_id'], row['judgement']])
partial.replace(directory / 'llm.csv')
PY
.venv/bin/python "$analysis/analyze.py" "$out"
