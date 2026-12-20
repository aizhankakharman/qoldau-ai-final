"""Inter-annotator agreement between the owner's gold labels and the other annotators.

Reads data/labels/labels.jsonl (owner, written by tools/label_app.py --review). Each owner
record carries `reference`: the other annotator's label as it was when the owner first labeled
the item (the others may re-save later; that must not change the comparison), and says how it
was made:

  review_mode = "blind"      the other label was hidden -> Cohen's kappa (honest agreement),
                             from the owner's FIRST label of the item (a later correction made
                             after seeing disagreements must not raise kappa)
  review_mode = "prefilled"  the other label was shown and confirmed or corrected ->
                             correction rate only (agreement here is biased upwards), from the
                             owner's latest label; time per item from the first save, with the
                             count of confirmations faster than 3 s (possible rubber-stamping)

include is compared on every item; the four fields on items both kept (include = yes).
Kappa gets a 95% percentile bootstrap interval over items (seed 0).

Writes experiments/agreement.json and experiments/agreement.md.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.label_app import _is_included  # noqa: E402  (same include parsing as the labeling tool)
FIELDS = ["product", "problem_type", "customer_request", "language"]


def events(path: Path) -> list[dict]:
    out: list[dict] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("id"):
                    out.append(row)
    return out


def first_and_latest(rows: list[dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    """Per id: the first record that carries review_mode, and the latest record."""
    first: dict[str, dict] = {}
    last: dict[str, dict] = {}
    for row in rows:
        i = str(row["id"])
        last[i] = row
        if "review_mode" in row and i not in first:
            first[i] = row
    return first, last


def kappa(a: list[str], b: list[str]) -> float | None:
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / (n * n)
    if pe == 1.0:
        return None  # one class only on both sides: kappa undefined
    return (po - pe) / (1 - pe)


def kappa_ci(a: list[str], b: list[str], n_boot: int = 2000) -> tuple[float | None, float | None]:
    rng = random.Random(0)
    n = len(a)
    vals = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        k = kappa([a[i] for i in idx], [b[i] for i in idx])
        if k is not None:
            vals.append(k)
    if len(vals) < n_boot // 2:
        return None, None
    vals.sort()
    m = len(vals) - 1
    return vals[round(0.025 * m)], vals[round(0.975 * m)]


def inc(row: dict) -> str:
    return "yes" if _is_included(row.get("include")) else "no"


def compare(pairs: list[tuple[dict, dict]], with_kappa: bool) -> dict:
    rows = {}
    for field in ["include"] + FIELDS:
        if field == "include":
            sub = pairs
            a = [inc(o) for o, _ in sub]
            b = [inc(r) for _, r in sub]
        else:
            sub = [(o, r) for o, r in pairs if inc(o) == "yes" and inc(r) == "yes"]
            a = [str(o.get(field, "")) for o, _ in sub]
            b = [str(r.get(field, "")) for _, r in sub]
        n = len(sub)
        agree = sum(x == y for x, y in zip(a, b))
        row = {"n": n, "agreement": agree / n if n else None, "changed": n - agree}
        if with_kappa:
            k = kappa(a, b)
            lo, hi = kappa_ci(a, b) if n else (None, None)
            row.update({"kappa": k, "kappa_ci95": [lo, hi]})
        rows[field] = row
    return rows


def fmt(x: float | None, pct: bool = False) -> str:
    if x is None:
        return "—"
    return f"{100 * x:.1f}%" if pct else f"{x:.2f}"


def build(rows: list[dict]) -> tuple[dict, list[str]]:
    """Agreement report from all the owner's label events (each with its `reference` snapshot)."""
    first, owner = first_and_latest(rows)
    out: dict = {"owner_labels": len(owner),
                 "by_mode": dict(Counter(r.get("review_mode", "none") for r in owner.values()))}
    md = ["# Inter-annotator agreement", "",
          f"Owner labels: {len(owner)}; by mode: {out['by_mode']}.", ""]
    for mode, with_kappa, title in [
        ("blind", True, "Blind subset (other label hidden): Cohen's kappa"),
        ("prefilled", False, "Pre-filled review (other label shown): share of labels the owner changed"),
    ]:
        source = first if mode == "blind" else owner  # blind: the label given blind, never a later fix
        pairs = [(o, o["reference"]) for o in source.values()
                 if o.get("review_mode") == mode and isinstance(o.get("reference"), dict)]
        by_annotator = Counter(r.get("annotator", "") for _, r in pairs)
        res = compare(pairs, with_kappa)
        timed = [first[str(o["id"])].get("review_seconds") for o, _ in pairs]
        secs = sorted(t for t in timed if isinstance(t, (int, float)))
        median_sec = secs[len(secs) // 2] if secs else None
        fast = sum(t < 3 for t in secs)
        out[mode] = {"items": len(pairs), "by_annotator": dict(by_annotator), "fields": res,
                     "median_seconds_per_item": median_sec, "saved_under_3s": fast,
                     "without_timing": len(timed) - len(secs)}
        md += [f"## {title}", "",
               f"Items: {len(pairs)} ({dict(by_annotator)}); median time per item: "
               f"{'—' if median_sec is None else f'{median_sec:.0f} s'}; saved in under 3 s: {fast}"
               f" ({fmt(fast / len(secs) if secs else None, True)}); without timing: {len(timed) - len(secs)}.", ""]
        if with_kappa:
            md += ["| field | n | raw agreement | kappa | 95% CI |", "|---|---|---|---|---|"]
            for f, r in res.items():
                lo, hi = r["kappa_ci95"]
                md.append(f"| {f} | {r['n']} | {fmt(r['agreement'], True)} | {fmt(r['kappa'])} | "
                          f"{fmt(lo)} – {fmt(hi)} |")
        else:
            md += ["| field | n | kept as is | changed by owner |", "|---|---|---|---|"]
            for f, r in res.items():
                md.append(f"| {f} | {r['n']} | {fmt(r['agreement'], True)} | {r['changed']} |")
        md.append("")
    return out, md


def main() -> None:
    rows = events(ROOT / "data/labels/labels.jsonl")
    if not rows:
        sys.exit("no owner labels in data/labels/labels.jsonl yet")
    out, md = build(rows)
    (ROOT / "experiments").mkdir(exist_ok=True)
    (ROOT / "experiments/agreement.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (ROOT / "experiments/agreement.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
