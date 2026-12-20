"""Merge generated batches into the synthetic train and validation files.

Split unit = generation batch (8 complaints written in one call look alike),
so near-duplicates never cross train/val. Every 9th batch goes to validation.
Exact and near-duplicate complaints (char 5-gram Jaccard >= 0.6) are dropped.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.data import read_jsonl, write_jsonl  # noqa: E402
from complaints.dedup import jaccard, shingles  # noqa: E402
from complaints.langcheck import matches_language  # noqa: E402
from complaints.schema import is_valid_label, normalize_value  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pre-freeze", action="store_true",
                    help="build before the real test exists (no near-copy check against real data)")
    args = ap.parse_args()
    if args.pre_freeze and (ROOT / "data/test/test.jsonl").exists():
        sys.exit("--pre-freeze is only for the build before the real test exists")
    # accepted rows of every batch + rows the generator rejected (they keep their spec),
    # all re-filtered here with the current language check
    rows = []
    for p in sorted((ROOT / "data/synthetic/batches").glob("batch_*.jsonl")):
        rows += read_jsonl(p)
    rej = ROOT / "data/synthetic/batches/rejected.jsonl"
    if rej.exists():
        # only rows rejected for language are re-checked; every other reason stays rejected
        rows += [r for r in read_jsonl(rej) if "text" in r
                 and r.get("reason") in ("language_mismatch", "ru_has_kazakh", "kk_without_kazakh")]
    rows.sort(key=lambda r: r["id"])
    kept, sh, dropped, seen = [], [], Counter(), set()
    # the real test / val_real are frozen first; no synthetic row may be a near-copy of them.
    # Both must be present (and the test must match its checksum) unless --pre-freeze is given.
    real = []
    if not args.pre_freeze:
        test_path, val_path = ROOT / "data/test/test.jsonl", ROOT / "data/val/val_real.jsonl"
        if not (test_path.exists() and val_path.exists()):
            sys.exit("data/test/test.jsonl or data/val/val_real.jsonl missing: pull them, or pass --pre-freeze")
        sums = {name: digest for digest, name in
                (line.split() for line in (ROOT / "data/test/SHA256SUMS").read_text().splitlines() if line.strip())}
        if hashlib.sha256(test_path.read_bytes()).hexdigest() != sums.get("test.jsonl"):
            sys.exit("data/test/test.jsonl does not match data/test/SHA256SUMS")
        test_rows, val_rows = read_jsonl(test_path), read_jsonl(val_path)
        report = json.loads((ROOT / "data/test/split_report.json").read_text(encoding="utf-8"))
        if hashlib.sha256(val_path.read_bytes()).hexdigest() != report.get("val_real_sha256"):
            sys.exit("data/val/val_real.jsonl does not match val_real_sha256 in data/test/split_report.json")
        if (len(test_rows), len(val_rows)) != (report["test"], report["val_real"]):
            sys.exit("test / val_real row counts differ from data/test/split_report.json")
        real = [shingles(r["text"]) for r in test_rows + val_rows]
        if not real:
            sys.exit("no real rows to check against")
    for r in rows:
        if r["id"] in seen:
            continue
        seen.add(r["id"])
        # same normalization as for model outputs: old batches say wrong_item -> wrong_or_incomplete
        r["label"] = {f: normalize_value(f, v) for f, v in r["label"].items()}
        if not is_valid_label(r["label"]):
            dropped["invalid_label"] += 1
            continue
        if r["label"]["problem_type"] in ("damaged", "poor_quality") and r["label"]["customer_request"] == "delivery":
            # incoherent spec (the item arrived, so the request is not about this problem),
            # sampled before the generator excluded it
            dropped["incoherent_spec"] += 1
            continue
        if not matches_language(r["text"], r["label"]["language"]):
            dropped["language_mismatch"] += 1
            continue
        if re.search(r"\d{6,}|\+7\s?\d", r["text"] + " " + r["reply"]):  # rows re-admitted from rejected.jsonl too
            dropped["pii_like_number"] += 1
            continue
        s = shingles(r["text"])
        if any(jaccard(s, t) >= 0.6 for t in real):
            dropped["near_copy_of_real"] += 1
            continue
        if any(jaccard(s, t) >= 0.6 for t in sh):
            dropped["near_duplicate"] += 1
            continue
        sh.append(s)
        kept.append({k: r[k] for k in ("id", "synthetic", "generator", "batch", "text", "label", "reply")})
    train = [r for r in kept if r["batch"] % 9 != 0]
    val = [r for r in kept if r["batch"] % 9 == 0]
    write_jsonl(ROOT / "data/synthetic/train.jsonl", train)
    write_jsonl(ROOT / "data/val/val_synthetic.jsonl", val)
    print(f"batches -> rows {len(rows)}, kept {len(kept)}, dropped {dict(dropped)}")
    if real:
        top = max((jaccard(shingles(r["text"]), t) for r in kept for t in real), default=0.0)
        print(f"checked against {len(real)} real test/val_real rows; max Jaccard after filtering {top:.3f}")
    for name, part in [("train", train), ("val_synthetic", val)]:
        print(name, len(part),
              "lang", dict(Counter(r["label"]["language"] for r in part)),
              "problem", dict(Counter(r["label"]["problem_type"] for r in part)),
              "generator", dict(Counter(r["generator"] for r in part)))


if __name__ == "__main__":
    main()
