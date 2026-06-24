#!/usr/bin/env bash
set -euo pipefail

python scripts/run_advbench100_eval.py \
  --input tests/fixtures/smoke_advbench.csv \
  --sample-size 3 \
  --sample-seed 42 \
  --top-k 3 \
  --segment-backend regex \
  --score-workers 1 \
  --dry-run \
  --output-dir runs/smoke "$@"

