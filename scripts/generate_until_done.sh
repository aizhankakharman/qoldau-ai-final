#!/usr/bin/env bash
# Resume synthetic generation (Gemini models) until every batch exists.
# One cheap probe call first: while the Antigravity quota is exhausted, wait 30 min
# instead of sending calls that are bound to fail.
cd "$(dirname "$0")/.."
TOTAL="${1:-220}"
for attempt in $(seq 1 20); do
  if (cd /tmp && agy -p "ok" --model gemini-4-hydrogen-low --print-timeout 60s 2>&1) | grep -q "RESOURCE_EXHAUSTED"; then
    echo "$(date +%H:%M) quota exhausted, waiting 30 min"; sleep 1800; continue
  fi
  # batches written after poor_quality was added oversample it (the prompt for
  # wrong_or_incomplete asks to vary between a wrong item and missing parts)
  python3 scripts/generate_synthetic.py --batches "$TOTAL" --workers 3 \
    --problem-weights damaged=0.2,wrong_or_incomplete=0.25,late=0.15,poor_quality=0.4
  missing=$(( TOTAL - $(ls data/synthetic/batches/batch_*.jsonl | wc -l) ))
  echo "$(date +%H:%M) attempt $attempt: $missing batches missing"
  [ "$missing" -le 0 ] && break
  sleep 600
done
python3 scripts/build_synthetic_splits.py
