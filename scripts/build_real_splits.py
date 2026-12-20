"""Turn hand labels into the frozen real test set and the real validation set.

Run ONCE after labeling, then commit and push data/test/ BEFORE any training.

Steps
 1. latest label per id from the annotators' files data/labels/labels_<name>.jsonl, overridden
    by the owner's data/labels/labels.jsonl where the owner labeled the item; keep include == true
    (the owner states that they re-checked the annotators' labels and accepted them; this is not
    enforced by code, see the decision log in docs/PREREGISTRATION.md)
 2. join with the raw record (data/raw/pool.jsonl or manual.jsonl) for source metadata
 3. near-duplicates (char 5-gram Jaccard >= 0.6) are merged into one group
 4. split by group, stratified by language: about 15% of groups -> val_real, the rest -> test
    (deterministic: groups are ordered by a hash of their id)
 5. leakage check against synthetic train and val_synthetic (fails at Jaccard >= 0.6)
 6. refuses to run again once data/test/test.jsonl exists (the test set is frozen)
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from complaints.data import read_jsonl, write_jsonl  # noqa: E402
from complaints.dedup import max_similarity, near_duplicate_pairs  # noqa: E402
from complaints.schema import FIELDS, is_valid_label  # noqa: E402


# Deliberately over-strict: phones with any separators, +7, digit runs of 6+ (order numbers, also
# with dashes, dots or spaces), e-mails, @handles. It also hits dates and amounts; such matches are
# checked by hand and listed per complaint id in docs/pii_reviewed.json. A false alarm costs one
# look; a miss puts a phone number into a published file.
SEP = r"\s\-()./_*\u2010-\u2015\u2212"  # spaces, hyphens of every kind, brackets, dots, slashes
PII = re.compile(rf"(?:\d[{SEP}]*){{10,}}|\d[\d{SEP}]{{4,}}\d|\d{{6,}}|\+7"
                 r"|[\w.-]+\s?@\s?[\w-]+(?:\.[\w-]+)+|@\w{3,}|t\.me/|wa\.me/|\(at\)")
PII_REVIEWED = ROOT / "docs/pii_reviewed.json"


def latest_labels(path):
    latest = {}
    for row in read_jsonl(path):
        latest[row["id"]] = row
    return latest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-share", type=float, default=0.15)
    ap.add_argument("--min-test", type=int, default=300)
    ap.add_argument("--annotators", nargs="+", default=["colleague", "helper"],
                    help="annotator names: their labels are read from data/labels/labels_<name>.jsonl")
    args = ap.parse_args()
    if (ROOT / "data/test/test.jsonl").exists():
        # re-running after more labeling would move groups between val_real and test
        sys.exit("data/test/test.jsonl already exists: the test set is frozen, not rebuilt")

    raw = {}
    for name in ["pool.jsonl", "manual.jsonl"]:
        p = ROOT / "data/raw" / name
        if p.exists():
            raw.update({r["id"]: r for r in read_jsonl(p)})
    # the owner's labels first: an id the owner labeled is never taken from an annotator file
    owner_path = ROOT / "data/labels/labels.jsonl"
    reviewed = json.loads(PII_REVIEWED.read_text(encoding="utf-8")) if PII_REVIEWED.exists() else {}
    labels = {lid: {**lab, "annotator": "owner"}
              for lid, lab in (latest_labels(owner_path) if owner_path.exists() else {}).items()}
    owner_ids = set(labels)
    from_file = {}
    for name in args.annotators:  # explicit: a backup file in data/labels/ is never read as an annotator
        path = ROOT / "data/labels" / f"labels_{name}.jsonl"
        if not path.exists():
            sys.exit(f"{path} not found")
        for lid, lab in latest_labels(path).items():
            if lid in owner_ids:
                continue
            if lid in from_file:
                sys.exit(f"{lid} is labeled in {from_file[lid]} and {path.name}: label it in labels.jsonl first")
            from_file[lid] = path.name
            labels[lid] = {**lab, "annotator": name}

    items = []
    for lid, lab in labels.items():
        inc = lab.get("include")
        if not (inc is True or inc == "yes"):
            continue
        if any(f not in lab for f in FIELDS):
            sys.exit(f"{lid}: label row is missing a field ({lab['annotator']})")
        label = {f: lab[f] for f in FIELDS}
        if not is_valid_label(label):
            sys.exit(f"{lid}: invalid label {label}")
        if lid not in raw:
            sys.exit(f"{lid}: labeled but not in data/raw/pool.jsonl or manual.jsonl")
        src = raw[lid]
        text = (lab.get("text_clean") or "").strip()
        if not text:
            sys.exit(f"{lid}: empty text_clean")
        hits = [m.group(0) for m in PII.finditer(text) if m.group(0) not in reviewed.get(lid, [])]
        if hits:
            sys.exit(f"{lid} ({lab['annotator']}): text_clean may contain personal data {hits}: fix it in labels.jsonl "
                     f"or, if checked by hand and harmless, list it in {PII_REVIEWED.name}")
        items.append({
            "id": lid, "synthetic": False, "text": text, "label": label,
            "annotator": lab["annotator"],
            "source": src.get("source"), "platform": src.get("platform", src.get("app")),
            "url": src.get("url", ""), "date": src.get("date", src.get("date_seen", "")),
            "group": src.get("group", lid),
        })
    items.sort(key=lambda r: r["id"])

    # union near-duplicates into one group
    parent = {r["group"]: r["group"] for r in items}

    def find(g):
        while parent[g] != g:
            parent[g] = parent[parent[g]]
            g = parent[g]
        return g

    for i, j, _ in near_duplicate_pairs([r["text"] for r in items], threshold=0.6):
        parent[find(items[i]["group"])] = find(items[j]["group"])
    for r in items:
        r["group"] = find(r["group"])

    # group-level split, stratified by the language of the group's first item
    groups = defaultdict(list)
    for r in items:
        groups[r["group"]].append(r)
    by_lang = defaultdict(list)
    for g, rows in groups.items():
        by_lang[rows[0]["label"]["language"]].append(g)
    val_groups = set()
    for lang, gs in by_lang.items():
        gs.sort(key=lambda g: hashlib.sha256(g.encode()).hexdigest())
        val_groups.update(gs[:round(args.val_share * len(gs))])
    test = [r for r in items if r["group"] not in val_groups]
    val = [r for r in items if r["group"] in val_groups]
    if len(test) < args.min_test:
        sys.exit(f"only {len(test)} test complaints (< {args.min_test}); label more before freezing")


    report = {"test": len(test), "val_real": len(val)}
    for name, part in [("test", test), ("val_real", val)]:
        report[name + "_language"] = dict(Counter(r["label"]["language"] for r in part))
        report[name + "_problem_type"] = dict(Counter(r["label"]["problem_type"] for r in part))
        report[name + "_source"] = dict(Counter(r["platform"] for r in part))
        report[name + "_annotator"] = dict(Counter(r["annotator"] for r in part))
    report["groups"] = {"test": len({r["group"] for r in test}), "val_real": len({r["group"] for r in val})}
    # leakage: no test complaint may be a near-copy of any synthetic training or validation text
    for name in ["data/synthetic/train.jsonl", "data/val/val_synthetic.jsonl"]:
        other = [r["text"] for r in read_jsonl(ROOT / name)]
        for part_name, part in [("test", test), ("val_real", val)]:
            sims = max_similarity([r["text"] for r in part], other)
            report[f"max_sim_{part_name}_vs_{Path(name).stem}"] = round(max(sims), 3)
            if max(sims) >= 0.6:
                sys.exit(f"leakage: a {part_name} complaint is a near-copy of a row in {name} (sim {max(sims):.2f})")
    if {r["group"] for r in test} & {r["group"] for r in val}:
        sys.exit("a group crosses test and val_real")
    # SHA256SUMS and the report first, test.jsonl last (renamed into place): a crash never
    # leaves a test.jsonl without its checksum
    tmp = ROOT / "data/test/test.jsonl.tmp"
    write_jsonl(tmp, test)
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    write_jsonl(ROOT / "data/val/val_real.jsonl", val)
    report["val_real_sha256"] = hashlib.sha256((ROOT / "data/val/val_real.jsonl").read_bytes()).hexdigest()
    (ROOT / "data/test/SHA256SUMS").write_text(f"{digest}  test.jsonl\n")
    (ROOT / "data/test/split_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    tmp.rename(ROOT / "data/test/test.jsonl")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
