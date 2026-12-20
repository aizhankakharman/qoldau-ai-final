#!/usr/bin/env bash
# Download the finished Kaggle run and merge its logs/predictions into experiments/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
KAGGLE=(uvx --with six --from kaggle kaggle)
USER_NAME=$("${KAGGLE[@]}" config view | awk '/- username:/ {print $3}')
KERNEL="${USER_NAME}/dssc5113-complaints-runner${LANE:+-$LANE}"
"${KAGGLE[@]}" kernels status "$KERNEL"
OUT="$ROOT/outputs/kaggle${LANE:+_$LANE}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
# FETCH_PATTERN='^experiments/' downloads only the results (adapters stay on Kaggle for KERNEL_SOURCES)
"${KAGGLE[@]}" kernels output "$KERNEL" -p "$OUT" ${FETCH_PATTERN:+--file-pattern "$FETCH_PATTERN"}
python3 "$ROOT/scripts/kaggle/merge_results.py" "$OUT/experiments"
echo "downloaded to $OUT"
