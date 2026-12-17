#!/bin/bash
# Rebuilds the model-level tables of the results section from the result JSONs and checks they rest on the final FANTA config.
# Run from the repo root with the project venv. W&B access is only needed for `--refresh-budget` (wall time lives only in W&B).
#   bash src/scripts/figures/reproduce_results_tables.sh [--refresh-budget]
set -e
export PYTHONPATH=src
PY=${PYTHON:-.venv/bin/python}
if [ "$1" = "--refresh-budget" ]; then
    $PY -m scripts.analysis.fetch_training_budget
fi
$PY -m scripts.analysis.audit_result_origin --only-stale
$PY -m scripts.figures.generate_resource_level_tables
$PY -m scripts.figures.retarget_data_paths
