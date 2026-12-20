"""Merge a downloaded Kaggle experiments/ folder into the repository's experiments/:
new rows of runs.csv are appended (no duplicates), prediction files are copied."""
import csv
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
src = Path(sys.argv[1])
dst = ROOT / "experiments"
dst.mkdir(exist_ok=True)

new_rows = list(csv.DictReader(open(src / "runs.csv"))) if (src / "runs.csv").exists() else []
old_path = dst / "runs.csv"
old_rows = list(csv.DictReader(open(old_path))) if old_path.exists() else []
seen = {(r["timestamp_utc"], r["run"], r["split"]) for r in old_rows}
rows = old_rows + [r for r in new_rows if (r["timestamp_utc"], r["run"], r["split"]) not in seen]
if rows:
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(old_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
for p in (src / "predictions").glob("*.jsonl"):
    shutil.copy2(p, dst / "predictions" / p.name)
lane = os.environ.get("LANE", "")  # two parallel runs must not overwrite each other's log
for name in ["kaggle_log.txt", "pip_freeze_kaggle.txt", "attached_adapters.json"]:
    if (src / name).exists():
        stem, ext = name.rsplit(".", 1)
        shutil.copy2(src / name, dst / (f"{stem}_{lane}.{ext}" if lane else name))
print(f"runs.csv: {len(old_rows)} -> {len(rows)} rows; predictions copied: {len(list((src / 'predictions').glob('*.jsonl')))}")
