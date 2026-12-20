#!/usr/bin/env bash
# Upload a snapshot of the repository to a private Kaggle dataset and start the
# private T4 kernel that executes the commands in the given plan file.
#   bash scripts/kaggle/push_run.sh plans/pilot.txt
# Then: bash scripts/kaggle/fetch.sh   (downloads experiments/ when the run is complete)
# Two runs at once (Kaggle allows 2 GPU sessions): LANE=b gives the run its own dataset and kernel.
#   LANE=b bash scripts/kaggle/push_run.sh plans/x.txt ; LANE=b bash scripts/kaggle/fetch.sh
# Trained adapters for --load-adapter (not in git): ADAPTERS="outputs/<run1> outputs/<run2>" ...
# Live demo instead of experiments: ENTRY=demo_entry.py LANE=demo ADAPTERS="outputs/demo_adapters/lora ..." \
#   bash scripts/kaggle/push_run.sh plans/demo.txt
# CPU-only session (does not use the 2 GPU slots): GPU=false ...
# Adapters from earlier runs without a laptop round trip: KERNEL_SOURCES="<owner>/<kernel> ..." mounts those
#   kernels' outputs; entry.py links their adapters to outputs/<run>/adapter (scripts/kaggle/attach_adapters.py).
set -euo pipefail
PLAN="$1"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
[ -f "$ROOT/scripts/kaggle/${ENTRY:-entry.py}" ] || { echo "no entry script scripts/kaggle/${ENTRY:-entry.py}" >&2; exit 1; }
KAGGLE=(uvx --with six --from kaggle kaggle)
USER_NAME=$("${KAGGLE[@]}" config view | awk '/- username:/ {print $3}')
SUFFIX="${LANE:+-$LANE}"
DS="${USER_NAME}/dssc5113-complaints-repo${SUFFIX}"
KERNEL="${USER_NAME}/dssc5113-complaints-runner${SUFFIX}"
STAGE="$(mktemp -d)"; trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/dataset" "$STAGE/kernel" "$STAGE/repo"

# snapshot: code + configs + data splits; never raw data, labels log or private files
cd "$ROOT"
# the recorded commit must be the code that runs: refuse uncommitted code changes
DATA=$(ls data/synthetic/train.jsonl data/val/*.jsonl data/test/test.jsonl data/test/SHA256SUMS 2>/dev/null || true)
# every shipped file must be tracked by git and unchanged (a failing git command also stops here)
git ls-files --error-unmatch src scripts app requirements-gpu.txt "$PLAN" $DATA >/dev/null \
  || { echo "some files to ship are not tracked by git" >&2; exit 1; }
DIRTY=$(git status --porcelain --untracked-files=all -- src scripts app requirements-gpu.txt "$PLAN" $DATA)
if [ -n "$DIRTY" ]; then
  echo "commit src/, scripts/, app/, requirements-gpu.txt, the plan and the data splits first:" >&2
  echo "$DIRTY" >&2; exit 1
fi
# commit + plan hash: a stale dataset version (same commit, older plan) is refused by entry.py
COMMIT="$(git rev-parse --short HEAD)-$(shasum -a 256 "$PLAN" | cut -c1-8)"
echo "$COMMIT" > "$STAGE/repo/GIT_COMMIT"
cp "$PLAN" "$STAGE/repo/plan.txt"
# only git-tracked files are shipped (never an ignored .env or kaggle.json)
# the demo also gets the committed results (its analytics pages read experiments/); experiment runs never
# do, so their runs.csv and the "do not overwrite test predictions" guard start from a clean state
SHIP_RESULTS=""
[ "${ENTRY:-entry.py}" = "demo_entry.py" ] && SHIP_RESULTS="$(git ls-files experiments)"
# adapters saved by an earlier run (each with its run_meta.json, checked again by run_experiment.py)
for a in ${ADAPTERS:-}; do
  [ -f "$a/adapter/run_meta.json" ] || { echo "$a/adapter/run_meta.json missing" >&2; exit 1; }
done
tar -czf "$STAGE/dataset/repo_snapshot.bin" -C "$ROOT" \
  $(git ls-files src scripts app requirements-gpu.txt) $DATA ${ADAPTERS:-} $SHIP_RESULTS \
  -C "$STAGE/repo" GIT_COMMIT plan.txt

cat > "$STAGE/dataset/dataset-metadata.json" <<JSON
{"title": "dssc5113-complaints-repo${SUFFIX}", "id": "$DS", "licenses": [{"name": "other"}]}
JSON
if "${KAGGLE[@]}" datasets status "$DS" >/dev/null 2>&1; then
  "${KAGGLE[@]}" datasets version -p "$STAGE/dataset" -m "snapshot $(cat "$STAGE/repo/GIT_COMMIT")"
else
  "${KAGGLE[@]}" datasets create -p "$STAGE/dataset"
fi
# wait until the new dataset version is ready; entry.py also checks the commit it received
for _ in $(seq 1 30); do
  "${KAGGLE[@]}" datasets status "$DS" 2>/dev/null | grep -qi ready && break
  sleep 10
done
KSRC=""
for k in ${KERNEL_SOURCES:-}; do
  # pushing to a source kernel would replace the output that holds its adapters
  [ "$k" != "$KERNEL" ] || { echo "$KERNEL cannot be its own kernel source: use another LANE" >&2; exit 1; }
  KSRC="${KSRC:+$KSRC, }\"$k\""
done
sed "s/__EXPECTED_COMMIT__/$COMMIT/" "$ROOT/scripts/kaggle/${ENTRY:-entry.py}" > "$STAGE/kernel/entry.py"
cat > "$STAGE/kernel/kernel-metadata.json" <<JSON
{"id": "$KERNEL", "title": "dssc5113-complaints-runner${SUFFIX}", "code_file": "entry.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": ${GPU:-true}, "enable_internet": true,
 "dataset_sources": ["$DS"], "competition_sources": [], "kernel_sources": [$KSRC]}
JSON
OUT=$("${KAGGLE[@]}" kernels push -p "$STAGE/kernel" 2>&1); echo "$OUT"
if echo "$OUT" | grep -qiE "error|not valid"; then echo "kernel NOT started" >&2; exit 1; fi  # the CLI exits 0 on errors
echo "started: $KERNEL"
