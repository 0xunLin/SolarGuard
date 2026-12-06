#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-.venv/bin/python}"
CONFIG="${1:-configs/default.yaml}"

echo "Running end-to-end replication pipeline with config=${CONFIG}..."
"${PYTHON}" -m pv_fault.cli all --config "${CONFIG}" --force-data
echo "Done. Check reports/tables/ and reports/figures/."
