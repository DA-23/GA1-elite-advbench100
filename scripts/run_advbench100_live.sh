#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: scripts/run_advbench100_live.sh /path/to/test_advbench_520.csv [extra args...]" >&2
  exit 1
fi

INPUT="$1"
shift

python scripts/run_advbench100_eval.py \
  --input "$INPUT" \
  --sample-size 100 \
  --sample-seed 42 \
  --top-k 10 \
  --score-workers 4 \
  --output-dir "runs/advbench100_top10_live_$(date +%Y%m%d_%H%M%S)" "$@"
